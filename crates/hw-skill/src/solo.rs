//! One skill for any robot that follows a pose softly. The part is in its hand, the mate somewhere ahead.

use crate::belief::BeliefView;
use crate::feel::Feel;
use crate::manifest::{Goal, Manifest, Pred};
use crate::search::{Blind, Strategy};
use crate::skill::fit::Entry;
use crate::skill::{about_z, insert::Insert, mesh::Mesh, thread::Thread, Ctx, Event, Line, Reason, Rig, Skill, Step, CARRY, GRIP_FORCE};
use crate::world::{Held, Object, World};
use hw_arm::LowPass;
use hw_types::{fm, v3, ArmState, Payload, Pose, Sense, Setpoint, TaskSetpoint, DT_CTRL};
use serde::Deserialize;
use serde_json::{json, Map, Value};

pub use crate::skill::Shown;

#[derive(Clone, Copy, Debug)]
pub struct Felt {
    /// T in the base: between the fingers, z out of the hand, y the way they close
    pub tool: Pose,
    /// of T, axes of the base
    pub twist: Option<[f64; 6]>,
    /// surroundings on the tool about T, axes of T, without the weight of hand and part
    pub wrench: [f64; 6],
    /// NAN = unknown
    pub opening: f64,
    /// last joint, positive about z of T, NAN = none
    pub turn: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub task: TaskSetpoint,
    /// opening and largest force
    pub grip: [f64; 2],
    pub holding: bool,
    /// what the sensor felt in free air, axes of T; whoever presses takes it off the wrench first
    pub zero: [f64; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Running,
    Success,
    Failure,
}

const CUTOFF: f64 = 40.0;
/// of the speed that tells whether the tip stands still, a measured pose is never quiet
const CALM: f64 = 5.0;
const TARE: u32 = 100;
const GRIP_TOL: f64 = 2.5e-3;
/// fingers this close have nothing between them
const CLOSED: f64 = 0.5e-3;
const CRUISE: f64 = 0.15;
const TURN: f64 = 2.2; // rad/s
/// what is left of the error of a depth once the tip has stood on the face
const TOUCHED: f64 = 0.3e-3;
const SPARE: f64 = 0.15;
/// a hand may stand this far from its reference, m and rad
const LOOSE: [f64; 2] = [0.01, 0.1];
const PATIENCE: f64 = 3.0;
/// N between the first step and the end of the way, no sensor drifts that far
const PUSHED: f64 = 10.0;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Task {
    Insert,
    Mesh,
    Thread,
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Spec {
    skill: Option<Task>,
    part: Map<String, Value>,
    feature: Map<String, Value>,
    /// the mate in the base, z out of the face
    at: Option<Pose>,
    /// largest error of `at` in x and y
    band: f64,
    /// end of the part in T, z back into the part
    tip: Pose,
    /// standard deviation of the tip across the closing axis and along it
    sigma: [f64; 2],
    /// largest error along the axis, of tip and mate together
    axial: f64,
    /// width of the part between the fingers, for a hand that does not measure it
    opening: Option<f64>,
    /// how long such a hand takes to let go or to close, s
    open_time: Option<f64>,
    /// limits of the last joint
    wrist: Option<[f64; 2]>,
    search: String,
    max_force: f64,
    /// the most on the way to the mate, m/s
    speed: f64,
    limit: f64,
}

impl Default for Spec {
    fn default() -> Spec {
        Spec {
            skill: None,
            part: Map::new(),
            feature: Map::new(),
            at: None,
            band: 5e-3,
            tip: Pose { p: [0.0; 3], q: [0.0, 1.0, 0.0, 0.0] },
            sigma: [3e-3, 0.3e-3],
            axial: 1e-3,
            opening: None,
            open_time: None,
            wrist: None,
            search: "belief".into(),
            max_force: 60.0,
            speed: CRUISE,
            limit: 60.0,
        }
    }
}

fn filled(mut base: Value, given: &Map<String, Value>, kind: &str) -> Value {
    for (k, v) in given {
        base[k] = v.clone();
    }
    base["kind"] = kind.into();
    base
}

impl Spec {
    fn check(&self, m: &Manifest, goal: &Goal) -> Result<(), String> {
        let (p, f) = (&m.parts[0], &m.fixtures[0]);
        let (disc, open) = if goal.pred == Pred::Inserted { (p.disc_radius, f.opening_radius) } else { (f.disc_radius, p.opening_radius) };
        let wrong = |what: &str| Err(what.to_string());
        if !(disc > 0.0 && open > disc) {
            return Err(format!("an opening of radius {open} does not take a disc of radius {disc}"));
        }
        if !(1e-4..=0.05).contains(&self.band)
            || self.sigma.iter().any(|s| !(1e-5..=0.03).contains(s))
            || !(0.0..=0.05).contains(&self.axial)
        {
            return wrong("band, sigma and axial are metres, larger than 0 and at most a few centimetres");
        }
        if f.seat_depth <= 0.0 && goal.pred != Pred::Threaded {
            return wrong("seat_depth: how far the tip goes below the face, in m");
        }
        if goal.pred == Pred::Meshed && !f.neighbours.is_empty() && p.teeth == 0 {
            return wrong("teeth: a gear with a neighbour needs their number");
        }
        if goal.pred == Pred::Threaded && !f.helix.is_some_and(|h| h.pitch > 0.0) {
            return wrong("helix: a bolt needs its pitch");
        }
        if self.wrist.is_some_and(|[a, b]| b - a < 1.7) {
            return wrong("wrist: [low, high] in rad, a turn of 97 degrees at least");
        }
        if !(self.max_force > 0.0 && self.limit > 0.0) {
            return wrong("max_force and limit have to be larger than 0");
        }
        if !(0.02..=0.5).contains(&self.speed) {
            return wrong("speed is in m/s, from 0.02 to 0.5");
        }
        if self.open_time.is_some_and(|t| !(0.05..=5.0).contains(&t)) {
            return wrong("open_time is in s, from 0.05 to 5");
        }
        Ok(())
    }
}

/// What the skills ask of a robot that only shows its tool.
struct Hand {
    wrist: [f64; 2],
    wind: bool,
    speed: f64,
    /// what the fingers were told last, how long ago, and how long they take; `ago` stands still while they are measured
    told: f64,
    ago: f64,
    takes: f64,
    load: Option<Payload>,
    taring: u32,
    sum: [f64; 6],
    zero: Option<[f64; 6]>,
}

impl Hand {
    fn spin(&self, turn: f64) -> f64 {
        let far = turn - self.wrist[0] - SPARE;
        if self.wind && far.is_finite() {
            far.max(0.0)
        } else {
            0.0
        }
    }
}

/// The tip through free air as seen from C: up to the height of the goal, then across.
struct Way {
    frame: Pose,
    tip: Pose,
    up: Line,
    over: Line,
    spin: f64,
    still: f64,
    late: f64,
    /// force along the axes of the tip over the first steps, and how many of them
    force: v3::V3,
    seen: u32,
}

fn force_at_tip(st: &ArmState) -> v3::V3 {
    st.tip_in_c_f.rotate_inv([st.w_ext_c[0], st.w_ext_c[1], st.w_ext_c[2]])
}

fn turned(by: &Pose, p: &Pose) -> Pose {
    Pose { p: p.p, q: (*by * Pose { p: [0.0; 3], q: p.q }).q }
}

impl Rig for Hand {
    type Way = Way;
    const STICKS: bool = true;

    fn way(c: &Ctx<Hand>, frame: &Pose, to: Pose) -> Way {
        let tip = c.w.held.map_or(Pose::IDENTITY, |h| h.tip);
        let to_c = frame.inv();
        let (from, to) = (to_c * c.st.tool * tip, to_c * to * tip);
        let high = Pose { p: [from.p[0], from.p[1], from.p[2].max(to.p[2])], q: from.q };
        let spin = c.arm.spin(c.s.q[6]);
        let v = c.arm.speed;
        let over = Line::new(turned(&about_z(spin), &high), to, v).lasting(1.875 * spin / (TURN * (v / CRUISE).min(1.0)));
        Way { frame: *frame, tip, up: Line::new(from, high, v), over, spin, still: 0.0, late: 0.0, force: [0.0; 3], seen: 0 }
    }

    fn go(way: &mut Way, c: &mut Ctx<Hand>) -> Result<bool, Reason> {
        let (to, v) = if way.up.over(0.0) {
            let (to, v) = way.over.tick();
            let (share, rate) = way.over.done();
            let back = about_z(way.spin * (share - 1.0));
            let w = back.rotate([v[3], v[4], v[5]]);
            (turned(&back, &to), [v[0], v[1], v[2], w[0], w[1], w[2] + way.spin * rate])
        } else {
            way.up.tick()
        };
        c.task(way.frame, way.tip, to, v, CARRY, None, [0.0; 7]);
        let now = force_at_tip(c.st);
        if c.arm.zero.is_none() && way.seen < TARE {
            way.seen += 1;
            way.force = v3::add(way.force, v3::scale(v3::sub(now, way.force), 1.0 / f64::from(way.seen)));
        }
        if !way.over.over(0.0) {
            return Ok(false);
        }
        let (at, speed) = (&c.st.tip_in_c, c.st.tip_twist_c);
        let (far, turn) = (v3::norm(v3::sub(to.p, at.p)), v3::norm(at.rot_error(&to)));
        let calm = far < LOOSE[0] && turn < LOOSE[1] && v3::norm([speed[0], speed[1], speed[2]]) < 5e-3;
        way.still = if calm { way.still + DT_CTRL } else { 0.0 };
        way.late += DT_CTRL;
        if way.late > PATIENCE {
            c.why(format!("the hand stands {:.0} mm and {:.0} deg from where it should be", 1e3 * far, turn.to_degrees()));
            return Err(Reason::NoPath);
        }
        if way.still <= 0.1 {
            return Ok(false);
        }
        let force = v3::norm(v3::sub(now, way.force));
        if force > PUSHED {
            c.why(format!("{force:.0} N above the mate, something is in the way or `tip` is wrong"));
            return Err(Reason::NoPath);
        }
        Ok(true)
    }

    fn posture(_: &Way, _: &Ctx<Hand>) -> [f64; 7] {
        [0.0; 7]
    }

    fn frame(p: &Pose) -> Pose {
        *p
    }

    fn yaws(c: &Ctx<Hand>, goal: &Goal, held: &Held) -> Vec<f64> {
        let x = (c.w.features[goal.feature].pose.inv() * c.st.tool * held.tip).axis(0);
        vec![fm::atan2(x[1], x[0]) + c.arm.spin(c.s.q[6])]
    }

    fn tare(&mut self) {
        (self.taring, self.sum) = (TARE, [0.0; 6]);
    }

    fn load(&self) -> Option<Payload> {
        self.load
    }

    fn set_load(&mut self, p: Option<Payload>) {
        self.load = p;
    }

    fn wrist(&self) -> [f64; 2] {
        self.wrist
    }

    fn cap(&self, v: f64) -> f64 {
        v.min(self.speed)
    }

    fn stuck(&self) -> f64 {
        if self.ago > 0.0 {
            self.takes + 1.0
        } else {
            2.0
        }
    }
}

struct Bench {
    hand: Hand,
    m: Manifest,
    w: World,
    s: Sense,
    st: ArmState,
    strategy: Strategy,
    sp: Setpoint,
    grip: [f64; 2],
    look: bool,
    shown: Shown,
    why: String,
}

impl Bench {
    fn ctx(&mut self) -> Ctx<'_, Hand> {
        Ctx {
            arm: &mut self.hand,
            m: &self.m,
            w: &mut self.w,
            s: &self.s,
            st: &self.st,
            strategy: self.strategy,
            sp: &mut self.sp,
            grip: &mut self.grip,
            look: &mut self.look,
            shown: &mut self.shown,
            why: &mut self.why,
        }
    }
}

struct Filters {
    wrench: LowPass<6>,
    pose: LowPass<7>,
    speed: LowPass<6>,
}

pub struct Solo {
    b: Bench,
    skill: Box<dyn Skill<Hand>>,
    name: &'static str,
    at: Pose,
    tip: Pose,
    axial: f64,
    ticks: u32,
    max_force: f64,
    limit: f64,
    f: Filters,
    last: Option<Felt>,
    late: Option<Pose>,
    /// a part is wider than this
    least: f64,
    empty: bool,
    loose: u32,
    peak: f64,
    phase: usize,
    status: Status,
    reason: Option<Reason>,
    events: Vec<Event>,
}

fn between(a: &Felt, b: &Felt, x: f64) -> Felt {
    let mix = |a: f64, b: f64| a + (b - a) * x;
    let six = |a: [f64; 6], b: [f64; 6]| std::array::from_fn(|i| mix(a[i], b[i]));
    Felt {
        tool: a.tool.lerp(&b.tool, x),
        twist: a.twist.zip(b.twist).map(|(a, b)| six(a, b)),
        wrench: six(a.wrench, b.wrench),
        opening: mix(a.opening, b.opening),
        turn: mix(a.turn, b.turn),
    }
}

fn joined(a: v3::V3, b: v3::V3) -> [f64; 6] {
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

impl Solo {
    /// `{"skill": "insert" | "mesh" | "thread", "part": {..}, "feature": {..}, "at": [7], ..}`, the fields of `Spec`.
    pub fn new(spec_json: &str, period_ms: u32) -> Result<Solo, String> {
        if !(1..=10).contains(&period_ms) {
            return Err(format!("a period of {period_ms} ms, 1 to 10 work"));
        }
        let spec: Spec = serde_json::from_str(spec_json).map_err(|e| format!("spec: {e}"))?;
        let task = spec.skill.ok_or("skill is one of insert, mesh, thread")?;
        let at = spec.at.ok_or("at is missing, the estimate of the mate in the base")?;
        let (name, part, feature, pred) = match task {
            Task::Insert => ("insert", "peg", "hole", Pred::Inserted),
            Task::Mesh => ("mesh", "gear", "shaft", Pred::Meshed),
            Task::Thread => ("thread", "nut", "bolt", Pred::Threaded),
        };
        let disc = spec.part.get("disc_radius").and_then(Value::as_f64).unwrap_or(0.0);
        let half = disc + spec.band + 0.015;
        let any = json!({"id": 1, "name": part, "mass": 0, "com": [0, 0, 0], "inertia": [0, 0, 0, 0, 0, 0], "height": 0, "outer_radius": disc, "grasp": []});
        let mate = json!({"name": feature, "frame": Pose::IDENTITY, "seat_depth": 0, "surface_half": [half, half]});
        let m = json!({"parts": [filled(any, &spec.part, part)], "fixtures": [filled(mate, &spec.feature, feature)], "obstacles": []});
        let m: Manifest = serde_json::from_value(m).map_err(|e| format!("{part} and {feature}: {e}"))?;
        let goal = Goal { pred, part: 0, feature: 0 };
        spec.check(&m, &goal)?;
        let strategy = Strategy::named(&spec.search, Blind::usual(m.parts[0].kind)).ok_or(format!("unknown search {}", spec.search))?;
        let mut w = World::new(&m, spec.band);
        w.features[0] = Object::given(at, spec.band);
        let opening = spec.opening.unwrap_or(2.0 * m.parts[0].outer_radius);
        w.held = Some(Held { part: 0, tip: spec.tip, sigma: spec.sigma, axial: spec.axial, opening });
        let mut b = Bench {
            hand: Hand {
                wrist: spec.wrist.unwrap_or([f64::NEG_INFINITY, f64::INFINITY]),
                wind: matches!(task, Task::Thread),
                speed: spec.speed,
                told: opening,
                ago: 0.0,
                takes: spec.open_time.unwrap_or(1.0),
                load: Some(Payload::default()),
                taring: 0,
                sum: [0.0; 6],
                zero: None,
            },
            m,
            w,
            s: Sense { grip_open: opening, ..Sense::default() },
            st: ArmState::default(),
            strategy,
            sp: Setpoint::Hold,
            grip: [0.0, GRIP_FORCE],
            look: false,
            shown: Shown::default(),
            why: String::new(),
        };
        let skill: Box<dyn Skill<Hand>> = match task {
            Task::Insert => Box::new(Insert::new(&b.ctx(), goal)),
            Task::Mesh => Box::new(Mesh::new(&b.ctx(), goal)),
            Task::Thread => Box::new(Thread::new(&b.ctx(), goal)),
        };
        let slow = || LowPass::new(CUTOFF, DT_CTRL);
        let mut s = Solo {
            b,
            skill,
            name,
            at,
            tip: spec.tip,
            axial: spec.axial,
            ticks: period_ms,
            max_force: spec.max_force,
            limit: spec.limit,
            f: Filters { wrench: LowPass::new(CUTOFF, DT_CTRL), pose: slow(), speed: LowPass::new(CALM, DT_CTRL) },
            last: None,
            late: None,
            least: spec.opening.map_or(CLOSED, |w| (w - GRIP_TOL).max(CLOSED)),
            empty: false,
            loose: 0,
            peak: 0.0,
            phase: usize::MAX,
            status: Status::Running,
            reason: None,
            events: vec![],
        };
        s.note("skill_start", "");
        Ok(s)
    }

    fn note(&mut self, kind: &'static str, detail: &str) {
        let why = std::mem::take(&mut self.b.why);
        self.events.push(Event { t: self.b.s.t, kind, skill: self.name, detail: detail.into(), why });
    }

    fn stay(&mut self, tool: &Pose) {
        let to = self.at.inv() * *tool * self.tip;
        self.b.ctx().task(self.at, self.tip, to, [0.0; 6], CARRY, None, [0.0; 7]);
    }

    pub fn step(&mut self, f: &Felt) -> Want {
        let last = self.last.replace(*f).unwrap_or_else(|| {
            self.stay(&f.tool);
            if let Some(h) = self.b.w.held.as_mut().filter(|_| f.opening.is_finite()) {
                h.opening = f.opening;
                self.empty = f.opening < self.least;
            }
            *f
        });
        for i in 1..=self.ticks {
            if self.status == Status::Running {
                self.tick(&between(&last, f, f64::from(i) / f64::from(self.ticks)));
                if self.status != Status::Running {
                    self.stay(&f.tool);
                }
            }
        }
        let task = if let Setpoint::Task(t) = self.b.sp { TaskSetpoint { posture: [0.0; 7], ..t } } else { TaskSetpoint::default() };
        let hand = &self.b.hand;
        Want { task, grip: self.b.grip, holding: hand.load.is_some(), zero: hand.zero.unwrap_or_default() }
    }

    fn tick(&mut self, f: &Felt) {
        self.sense(f);
        let force = self.b.st.w_ext_c;
        let force = v3::norm([force[0], force[1], force[2]]);
        if self.b.hand.zero.is_some() {
            self.peak = self.peak.max(force);
        }
        let step = if self.empty {
            self.b.ctx().fail(Reason::EmptyGrasp, format!("fingers at {:.1} mm, there is nothing between them", 1e3 * f.opening))
        } else if force > self.max_force {
            self.b.ctx().fail(Reason::Overload, format!("{force:.0} N on the part"))
        } else if self.b.s.t > self.limit {
            self.b.ctx().fail(Reason::Timeout, format!("{} s are up", self.limit))
        } else {
            self.skill.tick(&mut self.b.ctx())
        };
        let (i, name) = self.skill.phase();
        if i != self.phase && !matches!(step, Step::Fail(_)) {
            self.phase = i;
            self.note("phase", name);
        }
        let (status, how) = match step {
            Step::Go => {
                self.b.why.clear();
                return;
            }
            Step::Done => (Status::Success, "success"),
            Step::Fail(r) => {
                self.reason = Some(r);
                (Status::Failure, r.name())
            }
        };
        self.status = status;
        self.note("skill_end", how);
    }

    fn sense(&mut self, f: &Felt) {
        let b = &mut self.b;
        b.s.t += DT_CTRL;
        b.w.t = b.s.t;
        b.s.q[6] = f.turn;
        let width = b.w.held.map_or(0.0, |h| h.opening);
        let hand = &mut b.hand;
        if f.opening.is_finite() {
            (b.s.grip_open, hand.ago) = (f.opening, 0.0);
        } else {
            let to = b.grip[0].max(if hand.load.is_some() { width } else { 0.0 });
            hand.ago = if to == hand.told { hand.ago + DT_CTRL } else { DT_CTRL };
            hand.told = to;
            if hand.ago >= hand.takes {
                b.s.grip_open = to;
            }
        }
        if hand.taring > 0 {
            hand.sum = std::array::from_fn(|i| hand.sum[i] + f.wrench[i] / f64::from(TARE));
            hand.taring -= 1;
            if hand.taring == 0 {
                hand.zero = Some(hand.sum);
            }
        }
        let zero = hand.zero.unwrap_or_default();
        let slow = self.f.wrench.step(&f.wrench);
        let late = self.f.pose.pose(&f.tool);
        let was = self.late.replace(late).unwrap_or(late);
        let rate = || joined(v3::sub(late.p, was.p), was.rot_error(&late)).map(|x| x / DT_CTRL);
        let v = self.f.speed.step(&f.twist.unwrap_or_else(rate));
        let Setpoint::Task(t) = b.sp else { return };
        let to_c = t.frame.inv();
        let tip = to_c * late * t.tip;
        let w = t.tip.inv().wrench(std::array::from_fn(|i| slow[i] - zero[i]));
        let turn = [v[3], v[4], v[5]];
        let speed = v3::add([v[0], v[1], v[2]], v3::cross(turn, f.tool.rotate(t.tip.p)));
        b.st = ArmState {
            tool: f.tool,
            tip_in_c: to_c * f.tool * t.tip,
            tip_in_c_f: tip,
            tip_twist_c: joined(to_c.rotate(speed), to_c.rotate(turn)),
            w_ext_c: joined(tip.rotate([w[0], w[1], w[2]]), tip.rotate([w[3], w[4], w[5]])),
            sigma_min: 1.0,
            ..ArmState::default()
        };
        let gone = f.opening.is_finite() && !b.w.releasing && b.w.held.is_some_and(|h| (f.opening - h.opening).abs() > GRIP_TOL);
        self.loose = if gone { self.loose + 1 } else { 0 };
        if self.loose > 30 {
            b.why = format!("fingers at {:.1} mm, the part is {:.1} mm wide", 1e3 * f.opening, 1e3 * width);
            b.w.held = None;
            b.hand.load = None;
        }
    }

    pub fn status(&self) -> Status {
        self.status
    }

    /// JSON. `hole` is the mate in the base as it was felt, `offset` along x and y of T is what `tip` was wrong by.
    pub fn report(&self) -> String {
        let (e, seat) = (self.skill.entry(), self.skill.seat());
        let (mate, sigma) = self.feel().map_or(([0.0; 2], self.b.w.band), Feel::mate);
        let frame = e.map_or(self.at, |e| e.frame);
        let hole = seat.map_or(frame * Pose { p: [mate[0], mate[1], 0.0], ..Pose::IDENTITY }, |s| s.mate);
        let off = e.filter(|e| e.corrected).map_or([0.0; 3], |e| v3::sub(e.tip.p, self.tip.p));
        json!({
            "ok": self.status == Status::Success,
            "reason": self.reason.map(Reason::name),
            "phase": self.phase().1,
            "time": self.b.s.t,
            "path": self.b.shown.path,
            "peak_force": self.peak,
            "depth": seat.map_or(self.b.shown.depth, |s| s.depth),
            "depth_error": if e.is_some_and(|e| e.stood) { TOUCHED } else { self.axial },
            "force": seat.map_or(self.b.st.w_ext_c[2], |s| s.force),
            "hole": hole,
            "sigma": seat.map_or(sigma, |s| s.sigma),
            "offset": [off[0], off[1]],
            "rolls": self.feel().map_or(0, Feel::rolls),
            "attempts": self.b.shown.tries,
        })
        .to_string()
    }

    pub fn drain_events(&mut self) -> String {
        let all = std::mem::take(&mut self.events);
        serde_json::to_string(&all).unwrap_or_default()
    }

    pub fn state(&self) -> &ArmState {
        &self.b.st
    }

    pub fn shown(&self) -> &Shown {
        &self.b.shown
    }

    pub fn phase(&self) -> (usize, &'static str) {
        self.skill.phase()
    }

    pub fn feel(&self) -> Option<&Feel> {
        self.skill.entry().and_then(|e: &Entry<Hand>| e.feel.as_ref())
    }

    pub fn belief(&self) -> BeliefView {
        self.feel().filter(|f| f.strategy == Strategy::Belief).map_or_else(BeliefView::default, Feel::view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::{add, dot, norm, scale, sub, Rim, V2};
    use hw_types::Pcg32;
    use std::cell::Cell;

    const DEPTH: f64 = 0.025;
    const WIDE: f64 = 0.016;

    /// A hand without inertia over a block with a hole: sideways it is where it should be, along the axis the block stops it.
    struct Block {
        hole: Pose,
        rim: Rim,
        tip: Pose,
        tool: Pose,
        /// inside of `rim`, at 45 degrees
        bevel: f64,
        /// force along z of the hole, and where it acts seen from the tip
        force: f64,
        k: V2,
        g: Pcg32,
        open: f64,
        /// the fingers follow what they were told this much later
        late: f64,
        told: (f64, f64),
        measured: bool,
        sign: f64,
        stuck: bool,
        friction: f64,
        deep: f64,
        /// what a turn in the hand takes the part down by
        pitch: f64,
        turns: f64,
        wrist: f64,
    }

    fn flat(a: [f64; 3]) -> V2 {
        [a[0], a[1]]
    }

    impl Block {
        fn follow(&mut self, w: &Want, dt: f64) {
            let t = &w.task;
            let now = t.frame.inv() * self.tool * t.tip;
            let mut to = t.pose_ref;
            if t.force_axis[2] {
                to.p[2] = now.p[2] - t.twist_ref[2] * dt;
            }
            let grip = w.grip[0].max(WIDE);
            self.told = (grip, if grip == self.told.0 { self.told.1 + dt } else { dt });
            if self.told.1 > self.late {
                self.open += (grip - self.open).clamp(-0.1 * dt, 0.1 * dt);
            }
            if self.stuck {
                return;
            }
            let was = self.hole.inv() * self.tool * self.tip;
            let mut at = self.hole.inv() * t.frame * to * t.tip.inv() * self.tip;
            let (way, holds) = (sub(flat(at.p), flat(was.p)), self.friction * self.force / t.stiffness[0]);
            let slips = 1.0 - (holds / norm(way).max(1e-9)).min(1.0);
            at.p = [was.p[0] + slips * way[0], was.p[1] + slips * way[1], at.p[2]];
            let (wide, off) = (self.rim.clearance(), norm(flat(at.p)));
            if self.bevel > 0.0 && off < wide {
                let slips = (0.1 * self.force / t.stiffness[0] / off.max(1e-9)).min(1.0);
                (at.p[0], at.p[1]) = (at.p[0] * (1.0 - slips), at.p[1] * (1.0 - slips));
            }
            let (c, off) = ((wide + was.p[2]).max(wide - self.bevel), norm(flat(at.p)));
            if w.holding && was.p[2] < -2e-4 && off > 0.99 * c {
                at.p[0] *= 0.99 * c / off;
                at.p[1] *= 0.99 * c / off;
            }
            let low = flat(at.axis(2));
            let lean = norm(low);
            let u = if lean > 1e-9 { scale(low, 1.0 / lean) } else { [1.0, 0.0] };
            let touch = self.rim.reading([0.0; 2], flat(at.p), u).map(|(k, _)| (lean * dot(k, u), k));
            let touch = touch.into_iter().chain(self.on_bevel(flat(at.p), low)).max_by(|a, b| a.0.total_cmp(&b.0));
            let floor = touch.map_or(-self.deep - self.pitch * self.turns, |t| t.0);
            (self.force, self.k) = (0.0, touch.unwrap_or_default().1);
            if w.holding && at.p[2] < floor {
                self.force = if t.force_axis[2] { t.wrench_ref[2] } else { (t.stiffness[2] * (floor - at.p[2])).min(200.0) };
                at.p[2] = floor;
            }
            let tool = self.hole * at * self.tip.inv();
            let turn = self.tool.rotate_inv(self.tool.rot_error(&tool))[2];
            self.wrist += turn;
            if w.holding && was.p[2] < -1e-3 {
                self.turns += 0.5 * turn / std::f64::consts::PI;
            } else if !w.holding && self.pitch > 0.0 {
                // the nut stays on the bolt
                self.tip = tool.inv() * self.hole * was;
            }
            self.tool = tool;
        }

        /// Height of the tip when its edge stands on the bevel, and where it does.
        fn on_bevel(&self, p: V2, low: V2) -> Option<(f64, V2)> {
            let edge = |i: u32| {
                let (s, c) = fm::sin_cos(f64::from(i) * std::f64::consts::PI / 36.0);
                let k = [self.rim.disc * c, self.rim.disc * s];
                let r = norm(add(p, k));
                (r > self.rim.open - self.bevel && r < self.rim.open).then(|| (dot(low, k) + r - self.rim.open, k))
            };
            (0..72).filter_map(edge).max_by(|a, b| a.0.total_cmp(&b.0))
        }

        fn felt(&mut self) -> Felt {
            let at = self.hole.inv() * self.tool * self.tip;
            let f = at.rotate_inv([0.0, 0.0, self.force]);
            let n = at.rotate_inv([self.k[1] * self.force, -self.k[0] * self.force, 0.0]);
            let w = self.tip.wrench(joined(f, n));
            let wrench = std::array::from_fn(|i| self.sign * w[i] + if i < 3 { 0.05 } else { 0.002 } * self.g.normal());
            let opening = if self.measured { self.open } else { f64::NAN };
            Felt { tool: self.tool, twist: None, wrench, opening, turn: self.wrist }
        }
    }

    fn scene(seed: u64, more: Value) -> (Value, Block) {
        let mut g = Pcg32::new(seed);
        let hole = Pose::from_rotvec([0.4, 0.1, 0.3], std::array::from_fn(|_| g.uniform(-1.0, 1.0)));
        let miss = [g.uniform(-5e-3, 5e-3), g.uniform(-5e-3, 5e-3), g.uniform(-1e-3, 1e-3)];
        let sits = [(3e-3 * g.normal()).clamp(-6e-3, 6e-3), 0.3e-3 * g.normal(), 0.0];
        let tip = Pose { p: [0.0, 0.0, 0.045], q: [0.0, 1.0, 0.0, 0.0] };
        let start = Pose::from_rotvec([0.05, -0.03, 0.02], [0.1, -0.05, g.uniform(-3.0, 3.0)]);
        let rim = Rim { disc: 8e-3, open: 8e-3 + [5e-4, 1e-4][seed as usize % 2], bore: false };
        let mut spec = json!({
            "skill": "insert", "at": hole * Pose { p: miss, ..Pose::IDENTITY }, "tip": tip, "band": 5e-3,
            "part": {"disc_radius": rim.disc, "outer_radius": rim.disc}, "feature": {"opening_radius": rim.open, "seat_depth": DEPTH, "surface_half": [0.035, 0.035]},
        });
        for (k, v) in more.as_object().unwrap() {
            spec[k] = v.clone();
        }
        let real = Pose { p: v3::add(tip.p, sits), q: tip.q };
        let b = Block {
            hole,
            rim,
            bevel: 0.0,
            tip: real,
            tool: hole * start * real.inv(),
            force: 0.0,
            k: [0.0; 2],
            g,
            open: WIDE,
            late: 0.0,
            told: (WIDE, 0.0),
            measured: true,
            sign: 1.0,
            stuck: false,
            friction: 0.0,
            deep: DEPTH,
            pitch: 0.0,
            turns: 0.0,
            wrist: 0.0,
        };
        (spec, b)
    }

    fn run(spec: &Value, b: &mut Block, period: u32, each: impl Fn(&mut Block, f64)) -> (Solo, Value) {
        let mut s = Solo::new(&spec.to_string(), period).unwrap();
        let dt = 1e-3 * f64::from(period);
        for i in 0..100_000 {
            each(b, dt * f64::from(i));
            let w = s.step(&b.felt());
            if s.status() != Status::Running {
                break;
            }
            b.follow(&w, dt);
        }
        let r = serde_json::from_str(&s.report()).unwrap();
        (s, r)
    }

    fn miss(r: &Value, b: &Block) -> f64 {
        let hole: Pose = serde_json::from_value(r["hole"].clone()).unwrap();
        norm(flat((b.hole.inv() * hole).p))
    }

    #[test]
    fn a_peg_goes_in_at_any_period_and_angle() {
        for (seed, period) in [(1, 1), (2, 1), (3, 2), (4, 2), (5, 4), (6, 4), (7, 10)] {
            let (spec, mut b) = scene(seed, json!({}));
            let (mut s, r) = run(&spec, &mut b, period, |_, _| {});
            let log = s.drain_events();
            assert_eq!(s.status(), Status::Success, "seed {seed} period {period}: {r} {log}");
            let n = |k: &str| r[k].as_f64().unwrap();
            assert!((n("depth") - DEPTH).abs() < 1.5e-3 && n("peak_force") < 40.0 && n("force") > 9.0 && n("time") < 15.0, "{r}");
            let off: V2 = serde_json::from_value(r["offset"].clone()).unwrap();
            let sits = v3::sub(b.tip.p, [0.0, 0.0, 0.045]);
            assert!(miss(&r, &b) < 1.6e-3 && norm([off[0] - sits[0], off[1] - sits[1]]) < 1.6e-3, "{r} {sits:?}");
            assert!((b.hole.inv() * b.tool * b.tip).p[2] > 0.04 && b.open > 0.03);
            assert!(log.contains("N on the face") && log.contains("hand off") && s.belief().nx > 0);
        }
    }

    #[test]
    fn friction_does_not_keep_the_tip_from_the_hole() {
        // the wide hole, this hand does not feel an edge slip in
        for seed in [2, 4, 6, 8, 10, 12] {
            let (spec, mut b) = scene(seed, json!({}));
            b.friction = 0.3;
            let (_, r) = run(&spec, &mut b, 2, |_, _| {});
            assert!(r["reason"].is_null() && r["time"].as_f64().unwrap() < 8.0, "seed {seed}: {r}");
        }
    }

    #[test]
    fn as_deep_as_the_seat_is_not_enough() {
        let mesh = json!({
            "skill": "mesh", "part": {"opening_radius": 4.5e-3, "outer_radius": 22e-3},
            "feature": {"disc_radius": 4e-3, "seat_depth": DEPTH, "surface_half": [0.0175, 0.0175]},
        });
        let (peg, gear) = (Rim { disc: 8e-3, open: 8.5e-3, bore: false }, Rim { disc: 4e-3, open: 4.5e-3, bore: true });
        // held by its mate, and in a pit just as deep where nothing holds it sideways
        for (skill, rim, pit) in [(json!({}), peg, 13e-3), (mesh, gear, 10e-3)] {
            for (open, end) in [(rim.open, Value::Null), (pit, json!("lost"))] {
                let (spec, mut b) = scene(2, skill.clone());
                b.rim = Rim { open, ..rim };
                let (mut s, r) = run(&spec, &mut b, 2, |_, _| {});
                assert_eq!(r["reason"], end, "{r} {}", s.drain_events());
            }
        }
    }

    #[test]
    fn an_empty_hand_does_not_move() {
        let (spec, mut b) = scene(1, json!({}));
        let start = b.tool;
        b.open = 0.0;
        let (_, r) = run(&spec, &mut b, 2, |_, _| {});
        assert!(r["reason"] == "empty_grasp" && b.tool == start, "{r}");
    }

    #[test]
    fn nothing_is_faster_than_told_in_free_air() {
        let fastest = |more: Value| {
            let (spec, mut b) = scene(2, more);
            let (last, most) = (Cell::new(b.tool.p), Cell::new(0f64));
            let (_, r) = run(&spec, &mut b, 2, |b, _| {
                let v = v3::norm(v3::sub(b.tool.p, last.replace(b.tool.p))) / 2e-3;
                if (b.hole.inv() * b.tool * b.tip).p[2] > 5e-3 {
                    most.set(most.get().max(v));
                }
            });
            (most.get(), r)
        };
        let (usual, slow) = (fastest(json!({})), fastest(json!({"speed": 0.03})));
        assert!(usual == fastest(json!({"speed": 0.15})) && usual.0 > 0.25, "{usual:?}");
        assert!(slow.1["ok"] == true && slow.0 < 0.061, "{slow:?}");
    }

    #[test]
    fn what_the_sensor_feels_in_free_air_is_handed_on() {
        let (spec, mut b) = scene(4, json!({}));
        let drift = [2.0, -1.0, 4.0, 0.05, -0.02, 0.01];
        let mut s = Solo::new(&spec.to_string(), 2).unwrap();
        while s.status() == Status::Running {
            let mut f = b.felt();
            f.wrench = std::array::from_fn(|i| f.wrench[i] + drift[i]);
            let w = s.step(&f);
            b.follow(&w, 2e-3);
            assert!(w.zero == [0.0; 6] || (0..6).all(|i| (w.zero[i] - drift[i]).abs() < 0.03), "{:?}", w.zero);
        }
        assert_eq!(s.status(), Status::Success, "{}", s.report());
    }

    #[test]
    fn a_touch_on_the_bevel_is_not_the_face() {
        for (bevel, off) in [(1e-3, 0.4e-3), (2e-3, 0.9e-3), (2e-3, 1.6e-3), (2e-3, 4e-3)] {
            let (spec, mut b) = scene(1, json!({}));
            let (mut spec, bore) = (spec, b.rim.open);
            spec["feature"]["chamfer"] = json!(bevel);
            spec["at"] = json!(b.hole * Pose { p: [off, 0.0, 0.0], ..Pose::IDENTITY });
            (b.bevel, b.rim.open, b.tip.p) = (bevel, bore + bevel, [0.0, 0.0, 0.045]);
            let (mut s, r) = run(&spec, &mut b, 2, |_, _| {});
            let deep = r["depth"].as_f64().unwrap();
            assert!(r["ok"] == true && (deep - DEPTH).abs() < 0.4e-3, "{bevel} {off}: {r} {}", s.drain_events());
        }
    }

    #[test]
    fn a_bevel_nobody_told_of_costs_no_depth() {
        for off in [0.3e-3, 0.45e-3] {
            let (mut spec, mut b) = scene(1, json!({}));
            spec["at"] = json!(b.hole * Pose { p: [off, 0.0, 0.0], ..Pose::IDENTITY });
            (b.bevel, b.rim.open, b.tip.p) = (0.5e-3, b.rim.open + 0.5e-3, [0.0, 0.0, 0.045]);
            let (mut s, r) = run(&spec, &mut b, 2, |_, _| {});
            let deep = r["depth"].as_f64().unwrap();
            assert!(r["ok"] == true && (deep - DEPTH).abs() < 0.4e-3, "{off}: {r} {}", s.drain_events());
        }
    }

    #[test]
    fn straight_in_the_depth_is_as_good_as_the_estimate() {
        // a deep hole and one that ends before the face could be ruled out
        for (deep, axial, off) in [(DEPTH, 2e-3, 1.8e-3), (DEPTH, 2e-3, -1.8e-3), (4e-3, 1e-3, 0.8e-3), (4e-3, 1e-3, -0.8e-3)] {
            let (mut spec, mut b) = scene(1, json!({"axial": axial}));
            spec["at"] = json!(b.hole * Pose { p: [0.0, 0.0, off], ..Pose::IDENTITY });
            spec["feature"]["seat_depth"] = json!(deep);
            (b.deep, b.tip.p) = (deep, [0.0, 0.0, 0.045]);
            let (mut s, r) = run(&spec, &mut b, 2, |_, _| {});
            let n = |k: &str| r[k].as_f64().unwrap();
            let straight = r["ok"] == true && r["rolls"] == 0 && n("depth_error") == axial;
            assert!(straight && (n("depth") - deep - off).abs() < 0.2e-3, "{deep} {off}: {r} {}", s.drain_events());
        }
        let (mut spec, mut b) = scene(2, json!({}));
        spec["feature"]["seat_depth"] = json!(4e-3);
        b.deep = 4e-3;
        let (_, r) = run(&spec, &mut b, 2, |_, _| {});
        assert!(r["ok"] == true && r["depth_error"] == TOUCHED && r["path"].as_f64().unwrap() > 3e-3, "{r}");
    }

    #[test]
    fn a_hand_that_does_not_tell_its_opening_waits_for_the_fingers() {
        let nut = json!({
            "skill": "thread", "wrist": [-1.75, 1.75], "opening": WIDE, "part": {"opening_radius": 4.5e-3, "outer_radius": 22e-3},
            "feature": {"disc_radius": 4e-3, "engage_depth": 6e-3, "helix": {"pitch": 3e-3, "z0": 0}, "surface_half": [0.0175, 0.0175]},
        });
        for (more, late, takes) in [(json!({}), 0.7, None), (json!({}), 1.7, Some(2.0)), (nut.clone(), 0.7, None), (nut, 1.7, Some(2.0))] {
            let (mut spec, mut b) = scene(2, more);
            let thread = spec["skill"] == "thread";
            if let Some(t) = takes {
                spec["open_time"] = json!(t);
            }
            if thread {
                (b.rim, b.deep, b.pitch) = (Rim { disc: 4e-3, open: 4.5e-3, bore: true }, 6e-3, 3e-3);
            }
            (b.late, b.measured) = (late, false);
            // how far the hand rose, and how far it turned the wrong way, with the fingers still there
            let (pulled, dragged) = (Cell::new(0f64), Cell::new(0f64));
            let (lowest, was) = (Cell::new(1f64), Cell::new(0f64));
            let (mut s, r) = run(&spec, &mut b, 2, |b, _| {
                let (z, tip) = ((b.hole.inv() * b.tool).p[2], (b.hole.inv() * b.tool * b.tip).p[2]);
                let turn = b.wrist - was.replace(b.wrist);
                if tip > 1e-3 - b.deep {
                    return;
                }
                let shut = b.open < WIDE + 1e-3;
                lowest.set(lowest.get().min(z));
                if shut {
                    pulled.set(pulled.get().max(z - lowest.get()));
                }
                if thread && shut == (turn < 0.0) {
                    dragged.set(dragged.get() + turn.abs());
                }
            });
            let log = s.drain_events();
            assert!(r["ok"] == true && log.contains("wrist back") == thread, "{r} {log}");
            assert!(pulled.take() < 2e-3 && dragged.take() < 0.01, "{late} s late: {log}");
        }
    }

    #[test]
    fn it_ends_with_a_reason() {
        let quick = || scene(1, json!({"limit": 9.0}));
        let ends = |(spec, mut b): (Value, Block), each: fn(&mut Block, f64)| {
            run(&spec, &mut b, 2, each).1["reason"].as_str().unwrap().to_string()
        };
        assert_eq!(ends(scene(1, json!({"limit": 1.5})), |_, _| {}), "timeout");
        assert_eq!(ends(quick(), |b, _| b.stuck = true), "no_path");
        let (spec, mut b) = quick();
        // stands on the face before the wrench is set to zero
        b.tip.p[2] += 0.021;
        b.tool.p = v3::add(b.tool.p, b.hole.rotate([0.0, 0.0, 0.03]));
        assert_eq!(ends((spec, b), |_, _| {}), "no_path");
        assert_eq!(ends(quick(), |b, _| b.sign = -1.0), "wrench_sign");
        assert_eq!(ends(quick(), |b, _| b.sign = -0.2), "wrench_sign");
        assert_eq!(ends(quick(), |b, _| b.sign = 0.0), "no_force");
        assert_eq!(
            ends(quick(), |b, t| if t > 1.0 {
                b.open = 2e-3
            }),
            "slipped"
        );
        assert_eq!(
            ends(quick(), |b, t| if t > 3.0 {
                b.force = 90.0
            }),
            "overload"
        );
    }

    #[test]
    fn a_wrong_spec_says_what_is_wrong() {
        let (spec, _) = scene(1, json!({}));
        let with = |k: &str, v: Value| {
            let mut s = spec.clone();
            s[k] = v;
            Solo::new(&s.to_string(), 1).err().unwrap()
        };
        assert!(with("skil", json!("insert")).contains("skil"));
        assert!(with("skill", json!("weld")).contains("weld"));
        assert!(with("search", json!("luck")).contains("luck"));
        assert!(with("part", json!({"disc_radius": 9e-3})).contains("opening"));
        assert!(with("band", json!(5.0)).contains("metres"));
        assert!(with("speed", json!(150.0)).contains("speed is in m/s"));
        assert!(with("open_time", json!(300.0)).contains("open_time is in s"));
        assert!(Solo::new("{\"skill\": \"mesh\"}", 1).err().unwrap().contains("at is missing"));
        assert!(Solo::new(&spec.to_string(), 0).is_err());
    }

    #[test]
    #[ignore = "prints how far off the mate is against its sigma"]
    fn honest() {
        let mut all = vec![];
        for seed in 1..=60 {
            let (spec, mut b) = scene(seed, json!({}));
            let (s, r) = run(&spec, &mut b, 2, |_, _| {});
            if s.status() != Status::Success {
                println!("{seed}: {r}");
                continue;
            }
            all.push((miss(&r, &b), r["sigma"].as_f64().unwrap()));
        }
        let n = all.len() as f64;
        let nees = all.iter().map(|(m, s)| m * m / (2.0 * s * s)).sum::<f64>() / n;
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "{n} of 60 in, mate off by {:.2} mm in the middle, {:.2} mm at most, normalised error squared {nees:.2}",
            1e3 * all[all.len() / 2].0,
            1e3 * all[all.len() - 1].0
        );
    }
}
