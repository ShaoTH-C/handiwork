//! Finding the mate by feeling, up to a part that sits level in it or on it.

use super::{about_z, Ctx, Line, Reason, Rig, Step, CARRY, GRIP_FORCE};
use crate::belief::oriented;
use crate::contact::{add, centre_of_pressure, norm, scale, sub, Probe, Rim, SLOW, V2};
use crate::feel::{flat, low_side, Feel, PRESS};
use crate::jam;
use crate::manifest::{FeatureKind, Goal};
use crate::search::Strategy;
use hw_types::{fm, v3, Pose, Setpoint, DT_CTRL};
use std::f64::consts::PI;

/// taken for granted, the parts do not tell
pub const FRICTION: f64 = 0.3;
const HOVER: f64 = 0.012;
const DESCENT: f64 = 0.03;
/// from here on slowly, the face may be this much higher than the camera says
const NEAR: f64 = 2e-3;
const TOUCH: f64 = 2.0;
const TOUCH_PACE: f64 = 0.008;
const LANDED: f64 = 0.5e-3;
/// slow enough that falling into the hole does not hurt
const FEEL_PACE: f64 = 0.012;
const FEEL: [f64; 6] = [1500.0, 1500.0, 0.0, 100.0, 100.0, 80.0];
/// friction may stop the tip this far from its reference
const STICK: f64 = FRICTION * PRESS / FEEL[0];
/// a lead that is whole earlier shakes an arm that answers late
const SHORT: f64 = 0.5e-3;
const LEAD_TIME: f64 = 0.02;
pub const SOFT: [f64; 6] = [200.0, 200.0, 0.0, 50.0, 50.0, 50.0];
const LEVEL_TIME: f64 = 0.3;
const LEVEL_PRESS: f64 = 8.0;
/// the reference follows the tip with this time constant
const TRAIL: f64 = 0.025;
/// of the search, a new one begins around the last guess
const RESTARTS: u32 = 3;
/// tip still while the sensor does not feel the face, or that it pulls
const WRONG: f64 = 0.5;
const PULLS: f64 = -0.5;
const RISE: f64 = 0.3;
/// light, so that a collar does not hide what the teeth do
const LIGHT: f64 = 3.0;
/// once round, well above the friction under `LIGHT`: what no mate holds slides away
const ASIDE: f64 = 5.0;
const ROUND: f64 = 0.3;
const GIVE: f64 = 1e-3;
const OUT: f64 = 0.1;
const CLEAR: f64 = 3e-3;
/// the reference pulls with 15 N at most
const AHEAD: f64 = 0.01;
const OUT_TIME: f64 = 2.0;

enum Phase<W> {
    Start,
    Hover(W),
    Bias(f64),
    Down(f64),
    Settle(f64),
    Feel,
    Level { t: f64, lean: V2, at: V2 },
}

pub struct Entry<R: Rig> {
    pub goal: Goal,
    pub rim: Rim,
    /// C in W
    pub frame: Pose,
    pub tip: Pose,
    pub yaw: f64,
    yaws: Vec<f64>,
    pub posture: [f64; 7],
    pub feel: Option<Feel>,
    /// a blind search that has not seen all of its curve yet
    left: Option<Feel>,
    /// height of the face in C
    pub face: f64,
    /// it is where the tip stood, not what the camera or the caller says
    pub stood: bool,
    /// where the tip was when it met the face, a bevel is lower than the face there
    touched: Option<V2>,
    bevel: f64,
    pub xy: V2,
    /// speed limit along the axis while pressing
    pub pace: f64,
    last: (f64, Pose),
    phase: Phase<R::Way>,
    epoch: u32,
    was: Option<V2>,
    slow: f64,
    losses: u32,
    /// `tip` contains the in-hand offset that was felt
    pub corrected: bool,
    offset: V2,
    lead: V2,
}

impl<R: Rig> Entry<R> {
    pub fn new(c: &Ctx<R>, goal: Goal) -> Entry<R> {
        let (p, f) = (&c.m.parts[goal.part], &c.m.fixtures[goal.feature]);
        let bore = f.kind != FeatureKind::Hole;
        let rim = if bore {
            Rim { disc: f.disc_radius, open: p.opening_radius, bore }
        } else {
            Rim { disc: p.disc_radius, open: f.opening_radius + f.chamfer, bore }
        };
        let bevel = if bore { f.chamfer } else { f.chamfer + (p.outer_radius - p.disc_radius).max(0.0) };
        Entry {
            goal,
            rim,
            frame: Pose::IDENTITY,
            tip: Pose::IDENTITY,
            yaw: 0.0,
            yaws: vec![],
            posture: c.s.q,
            feel: None,
            left: None,
            face: 0.0,
            stood: false,
            touched: None,
            bevel,
            xy: [0.0; 2],
            pace: 0.0,
            last: (-1.0, Pose::IDENTITY),
            phase: Phase::Start,
            epoch: 0,
            was: None,
            slow: 0.0,
            losses: 0,
            corrected: false,
            offset: [0.0; 2],
            lead: [0.0; 2],
        }
    }

    pub fn depth(&self, c: &Ctx<R>) -> f64 {
        self.face - c.st.tip_in_c.p[2]
    }

    fn meet(&mut self, c: &Ctx<R>) {
        let tip = &c.st.tip_in_c;
        (self.face, self.stood, self.touched) = (tip.p[2], true, Some(flat(tip)));
    }

    /// How much further off a depth can be when the tip never stood on the face.
    pub fn doubt(&self, c: &Ctx<R>) -> f64 {
        c.w.held.filter(|_| !self.stood).map_or(0.0, |h| h.axial)
    }

    /// Where a part that went straight in stands first: on the bottom, on the teeth of the neighbour, on the thread.
    fn first_stop(&self, c: &Ctx<R>) -> f64 {
        let (p, f) = (&c.m.parts[self.goal.part], &c.m.fixtures[self.goal.feature]);
        match f.kind {
            FeatureKind::Bolt => f.engage_depth,
            FeatureKind::Shaft if !f.neighbours.is_empty() => f.seat_depth - p.width,
            _ => f.seat_depth,
        }
    }

    /// On a bevel of 45 degrees the first touch was as much too low as the tip was inside of its edge.
    fn lift_face(&mut self, c: &Ctx<R>) {
        let Some(met) = self.touched.take() else { return };
        let now = flat(&c.st.tip_in_c);
        let now = if self.corrected { sub(now, self.offset) } else { now };
        self.face += (self.rim.clearance() - norm(sub(now, met))).clamp(0.0, self.bevel);
    }

    /// between the two below their bevels
    pub fn play(&self) -> f64 {
        self.rim.clearance() - self.bevel
    }

    pub fn restart(&mut self) {
        self.phase = Phase::Start;
        self.losses = 0;
    }

    pub fn still(&self) -> f64 {
        self.slow
    }

    pub fn stir(&mut self) {
        self.slow = 0.0;
    }

    fn correct(&mut self, offset: V2) {
        let (s, co) = fm::sin_cos(self.yaw);
        let [x, y] = offset;
        self.tip = self.tip * Pose { p: [co * x + s * y, co * y - s * x, 0.0], ..Pose::IDENTITY };
        self.corrected = true;
        self.offset = offset;
    }

    pub fn stance(&self, lean: V2) -> Pose {
        let a = norm(lean);
        let turn = about_z(self.yaw);
        if a < 1e-9 {
            return turn;
        }
        Pose::from_axis_angle([0.0; 3], [-lean[1], lean[0], 0.0], a) * turn
    }

    fn above(&mut self, c: &Ctx<R>, axial: f64) -> Option<R::Way> {
        self.yaw = self.yaws.pop()?;
        let mut above = self.stance([0.0; 2]);
        above.p[2] = HOVER + axial;
        Some(R::way(c, &self.frame, self.frame * above * self.tip.inv()))
    }

    /// Press along the axis, the rest is soft and the lateral reference trails the tip.
    pub fn press(&mut self, c: &mut Ctx<R>, lean: V2, force: f64, k: [f64; 6]) {
        self.xy = add(self.xy, scale(sub(flat(&c.st.tip_in_c), self.xy), DT_CTRL / TRAIL));
        self.put(c, self.xy, 0.0, lean, k, Some(force));
        // the damping has to see a glide
        if let Setpoint::Task(t) = c.sp {
            t.twist_ref[..2].fill(0.0);
        }
    }

    /// A push across on top of `press`, N.
    fn aside(&self, c: &mut Ctx<R>, side: V2) {
        if let Setpoint::Task(t) = c.sp {
            for (i, f) in side.into_iter().enumerate() {
                t.pose_ref.p[i] += f / t.stiffness[i];
            }
        }
    }

    pub fn put(&mut self, c: &mut Ctx<R>, xy: V2, z: f64, lean: V2, k: [f64; 6], force: Option<f64>) {
        let to = Pose { p: [xy[0], xy[1], z], q: self.stance(lean).q };
        let (t, was) = std::mem::replace(&mut self.last, (c.s.t, to));
        let mut twist = [0.0; 6];
        if c.s.t - t < 1.5 * DT_CTRL {
            let (v, w) = (v3::sub(to.p, was.p), was.rot_error(&to));
            // a jump of the reference is not a speed
            if v3::norm(v) < 1e-4 && v3::norm(w) < 2e-3 {
                twist = std::array::from_fn(|i| if i < 3 { v[i] } else { w[i - 3] } / DT_CTRL);
            }
        }
        if force.is_some() {
            twist[2] = self.pace;
        }
        c.task(self.frame, self.tip, to, twist, k, force, self.posture);
    }

    pub fn watch(&mut self, c: &mut Ctx<R>) {
        let v = c.st.tip_twist_c[2];
        self.slow = if v.abs() < SLOW { self.slow + DT_CTRL } else { 0.0 };
        let now = flat(&c.st.tip_in_c);
        if !matches!(self.phase, Phase::Start | Phase::Hover(_) | Phase::Bias(_)) {
            if let Some(was) = self.was {
                c.shown.path += norm(sub(now, was));
            }
            self.was = Some(now);
        }
        let lean = low_side(&c.st.tip_in_c);
        let press = c.st.w_ext_c[2];
        let depth = self.depth(c);
        let r = self.rim.disc;
        let found = if depth > 1.5e-3 { jam::from_wrench(&c.st.w_ext_c, depth, r, FRICTION) } else { None };
        let probe = Probe {
            press,
            sink: -depth - norm(lean) * r,
            depth,
            seat: c.m.fixtures[self.goal.feature].seat_depth,
            speed: v,
            still: self.slow,
            touch: self.feel.as_ref().and_then(Feel::touch),
            jam: found,
        };
        c.shown.contact = probe.state();
        c.shown.depth = depth;
        c.shown.jam = found.map_or(0.0, |j| j.index);
        c.shown.lean = lean;
        c.shown.cop = if press > 2.0 { centre_of_pressure(&c.st.w_ext_c) } else { [0.0; 2] };
    }

    fn feeling(&self, c: &Ctx<R>, centre: V2, band: f64) -> Feel {
        let held = c.w.held.map_or([3e-3, 0.3e-3], |h| h.sigma);
        let y = self.frame.rotate_inv(c.st.tool.axis(1));
        let n = fm::hypot(y[0], y[1]).max(1e-9);
        let cov = oriented([y[0] / n, y[1] / n], held[1], held[0]);
        let half = c.m.fixtures[self.goal.feature].surface_half;
        let outer = c.m.parts[self.goal.part].outer_radius;
        let room = if self.rim.bore { [outer - self.rim.disc; 2] } else { half.map(|h| h - self.rim.disc) };
        Feel::new(c.strategy, self.rim, centre, band, cov, room)
    }

    fn follow_board(&mut self, c: &Ctx<R>) {
        let o = &c.w.features[self.goal.feature];
        let shift = v3::norm(v3::sub(o.pose.p, self.frame.p));
        if self.epoch == o.epoch && shift < 1e-3 {
            return;
        }
        let known = self.feel.as_ref().map(|f| *f.estimate());
        let here = self.frame.apply(c.st.tip_in_c.p);
        let anew = self.epoch != o.epoch;
        self.epoch = o.epoch;
        self.frame = Pose { p: [o.pose.p[0], o.pose.p[1], self.frame.p[2]], q: o.pose.q };
        let at = flat(&Pose { p: self.frame.inv().apply(here), q: [1.0, 0.0, 0.0, 0.0] });
        self.xy = at;
        let moved = sub(at, flat(&c.st.tip_in_c));
        self.touched = self.touched.filter(|_| !anew).map(|p| add(p, moved));
        if let Some(f) = self.feel.as_mut().filter(|_| c.blind() && !anew) {
            f.again(at);
        } else if self.feel.is_some() {
            let (centre, band) = match known {
                Some(e) if !anew => (e.mean, 3e-3 + e.sigma),
                _ => ([0.0; 2], o.band),
            };
            self.feel = Some(self.feeling(c, centre, band).from(at));
        }
    }

    /// Done when the part sits in or on its mate, level.
    pub fn tick(&mut self, c: &mut Ctx<R>) -> Step {
        let Some(held) = c.w.held.filter(|h| h.part == self.goal.part) else { return Step::Fail(Reason::Slipped) };
        self.watch(c);
        let z = c.st.tip_in_c.p[2];
        let next = match &mut self.phase {
            Phase::Start => {
                let o = c.w.features[self.goal.feature];
                c.shown.tries += 1;
                c.why(format!("mate within {:.1} mm of the estimate", 1e3 * o.band));
                let same = c.blind() && self.epoch == o.epoch;
                self.left = self.feel.take().or(self.left.take()).filter(|f| same && f.strategy == c.strategy);
                self.epoch = o.epoch;
                self.frame = R::frame(&o.pose);
                self.tip = held.tip;
                self.corrected = false;
                self.yaws = R::yaws(c, &self.goal, &held);
                *c.grip = [0.0, GRIP_FORCE];
                match self.above(c, held.axial) {
                    Some(m) => Phase::Hover(m),
                    None => return c.fail(Reason::Unreachable, "no way to hold the part over its mate"),
                }
            }
            Phase::Hover(way) => match R::go(way, c) {
                Ok(true) => {
                    self.posture = R::posture(way, c);
                    c.arm.tare();
                    c.why(format!("{:.0} mm above the estimate", 1e3 * (HOVER + held.axial)));
                    Phase::Bias(0.0)
                }
                Ok(false) => return Step::Go,
                Err(e) => match self.above(c, held.axial) {
                    Some(m) => Phase::Hover(m),
                    None => return Step::Fail(e),
                },
            },
            Phase::Bias(t) => {
                *t += DT_CTRL;
                let over = *t > 0.12;
                self.xy = [0.0; 2];
                self.put(c, [0.0; 2], HOVER + held.axial, [0.0; 2], CARRY, None);
                if !over {
                    return Step::Go;
                }
                c.why("wrench set to zero in free air");
                Phase::Down(HOVER + held.axial)
            }
            Phase::Down(at) => {
                let loose = NEAR + held.axial;
                let near = *at <= loose;
                *at -= c.arm.cap(DESCENT) * DT_CTRL;
                let at = *at;
                self.pace = TOUCH_PACE;
                if near {
                    self.put(c, [0.0; 2], 0.0, [0.0; 2], CARRY, Some(PRESS));
                } else {
                    self.put(c, [0.0; 2], at, [0.0; 2], CARRY, None);
                }
                let force = c.st.w_ext_c[2];
                if near && self.slow > WRONG && force < TOUCH {
                    let (mm, side) = (1e3 * z.abs(), if z < 0.0 { "below" } else { "above" });
                    return if force < PULLS {
                        c.fail(Reason::WrenchSign, format!("{force:.1} N along the axis while something stops the part"))
                    } else {
                        c.fail(Reason::NoForce, format!("stands still {mm:.1} mm {side} the estimate and nothing pushes back"))
                    };
                }
                let through = -loose - 2e-3;
                // too deep for the face, and there is something to stand on
                let landed = -self.first_stop(c) > through && z < -held.axial - self.bevel - LANDED;
                if z < through || force > TOUCH && landed {
                    // went straight in, the camera has to do for the face
                    (self.face, self.stood, self.touched) = (0.0, false, None);
                    c.why(format!("no face down to {:.1} mm below the estimate", -1e3 * z));
                    Phase::Level { t: 0.0, lean: [0.0; 2], at: flat(&c.st.tip_in_c) }
                } else if force > TOUCH {
                    Phase::Settle(0.0)
                } else {
                    return Step::Go;
                }
            }
            Phase::Settle(t) => {
                *t += DT_CTRL;
                let over = *t > 0.12;
                let first = *t < 1.5 * DT_CTRL;
                if first {
                    self.meet(c);
                }
                self.xy = [0.0; 2];
                self.pace = FEEL_PACE;
                self.put(c, [0.0; 2], 0.0, [0.0; 2], FEEL, Some(PRESS));
                if self.face - z > 1.5e-3 {
                    c.why(format!("{:.1} mm below the first touch", 1e3 * (self.face - z)));
                    Phase::Level { t: 0.0, lean: [0.0; 2], at: flat(&c.st.tip_in_c) }
                } else if over {
                    // from a bevel it may have begun to slide in
                    if self.face - z < 0.3e-3 {
                        self.meet(c);
                    }
                    let band = c.w.features[self.goal.feature].band.max(0.5e-3);
                    let mut feel = self.left.take().unwrap_or_else(|| self.feeling(c, [0.0; 2], band));
                    feel.again([0.0; 2]);
                    self.feel = Some(feel);
                    c.why(format!("{:.1} N on the face", c.st.w_ext_c[2]));
                    Phase::Feel
                } else {
                    return Step::Go;
                }
            }
            Phase::Feel => match self.follow(c) {
                Some(p) => p,
                None if self.losses > RESTARTS => {
                    return c.fail(Reason::Lost, format!("began {} times around the best guess", self.losses))
                }
                None => return Step::Go,
            },
            Phase::Level { t, lean, at } => {
                *t += DT_CTRL;
                let aside = norm(sub(flat(&c.st.tip_in_c), *at));
                let (left, over) = (scale(*lean, (1.0 - *t / LEVEL_TIME).max(0.0)), *t > LEVEL_TIME + 0.05);
                self.press(c, left, LEVEL_PRESS, SOFT);
                if !over {
                    return Step::Go;
                }
                let depth = self.depth(c);
                let how = format!("{:.1} mm deep and level, {:.1} mm aside", 1e3 * depth, 1e3 * aside);
                if depth > 0.3e-3 && aside < self.rim.clearance() + 1e-3 {
                    c.why(how);
                    let play = self.play();
                    if let Some(f) = self.feel.as_mut().filter(|_| self.corrected) {
                        f.within(sub(flat(&c.st.tip_in_c), self.offset), play);
                    }
                    self.lift_face(c);
                    return Step::Done;
                }
                return self.lose(c, how);
            }
        };
        self.phase = next;
        Step::Go
    }

    fn follow(&mut self, c: &mut Ctx<R>) -> Option<Phase<R::Way>> {
        self.follow_board(c);
        let on_face = |mut p: Pose| {
            p.p[2] -= self.face;
            p
        };
        let (now, late) = (on_face(c.st.tip_in_c), on_face(c.st.tip_in_c_f));
        let feel = self.feel.as_mut()?;
        let (restarts, sigma) = (feel.restarts, feel.estimate().sigma);
        let aim = feel.update(&now, &late, &c.st.w_ext_c);
        self.losses += feel.restarts - restarts;
        let (caught, offset) = (feel.caught(), feel.estimate().offset);
        let felt = feel.strategy == Strategy::Belief;
        self.xy = aim.xy;
        if felt && R::STICKS {
            let short = sub(aim.xy, flat(&now));
            let want = scale(short, STICK / norm(short).max(SHORT));
            self.lead = add(self.lead, scale(sub(want, self.lead), DT_CTRL / LEAD_TIME));
        }
        self.put(c, add(aim.xy, self.lead), 0.0, aim.lean, FEEL, Some(PRESS));
        if !caught {
            return None;
        }
        self.xy = add(flat(&now), offset);
        let low = -1e3 * now.p[2];
        if felt {
            c.why(format!("tip {low:.2} mm below the face, sigma {:.2} mm", 1e3 * sigma));
            self.correct(offset);
        } else {
            c.why(format!("tip {low:.2} mm below the face"));
        }
        Some(Phase::Level { t: 0.0, lean: aim.lean, at: self.xy })
    }

    /// Not where it should be: feel again around the last guess, or give up.
    pub fn lose(&mut self, c: &mut Ctx<R>, why: String) -> Step {
        let past = self.depth(c) > c.m.fixtures[self.goal.feature].seat_depth + 1.5e-3 + self.doubt(c);
        self.back(c, why, past || self.feel.is_none())
    }

    /// With `up` from above, what was felt here tells nothing about the mate.
    pub fn back(&mut self, c: &mut Ctx<R>, why: String, up: bool) -> Step {
        if !c.blind() {
            self.losses += 1;
        }
        if self.losses > RESTARTS {
            return c.fail(Reason::Lost, format!("{why}, {} times", self.losses));
        }
        c.why(why);
        if up {
            self.phase = Phase::Start;
            return Step::Go;
        }
        let at = flat(&c.st.tip_in_c);
        c.shown.tries += 1;
        match self.feel.as_mut().filter(|_| c.blind()) {
            Some(f) => f.again(at),
            None => self.feel = Some(self.feeling(c, at, 3e-3).from(at)),
        }
        self.phase = Phase::Feel;
        Step::Go
    }

    pub fn phase(&self) -> (usize, &'static str) {
        match self.phase {
            Phase::Start | Phase::Hover(_) => (0, "hover"),
            Phase::Bias(_) => (1, "bias"),
            Phase::Down(_) | Phase::Settle(_) => (2, "touch"),
            Phase::Feel => (3, "feel"),
            Phase::Level { .. } => (4, "level"),
        }
    }
}

/// Is it the mate that holds the part, or has it only gone down as far beside it?
pub struct Proof {
    t: f64,
    at: V2,
    /// how far the push has moved it
    far: f64,
}

pub enum Verdict {
    Open,
    /// with this much play
    Holds(f64),
    Loose(Out),
}

impl Proof {
    pub fn new<R>(c: &Ctx<R>) -> Proof {
        Proof { t: 0.0, at: flat(&c.st.tip_in_c), far: 0.0 }
    }

    pub fn tick<R: Rig>(&mut self, c: &mut Ctx<R>, e: &mut Entry<R>) -> Verdict {
        e.pace = TOUCH_PACE;
        e.press(c, [0.0; 2], LIGHT, SOFT);
        self.far = self.far.max(norm(sub(flat(&c.st.tip_in_c), self.at)));
        if self.far > 2.0 * e.play() + GIVE {
            c.why(format!("{:.1} mm aside under {ASIDE} N, nothing holds the part", 1e3 * self.far));
            return Verdict::Loose(Out { t: 0.0, z: c.st.tip_in_c.p[2] });
        }
        if self.t >= ROUND {
            return Verdict::Holds(self.far);
        }
        let (s, co) = fm::sin_cos(2.0 * PI * self.t / ROUND);
        e.aside(c, scale([co, s], ASIDE));
        self.t += DT_CTRL;
        Verdict::Open
    }
}

/// Up again beside the mate.
pub struct Out {
    t: f64,
    z: f64,
}

impl Out {
    /// `None` until the entry looks for the mate again.
    pub fn tick<R: Rig>(&mut self, c: &mut Ctx<R>, e: &mut Entry<R>) -> Option<Step> {
        let mut k = SOFT;
        k[2] = 1500.0;
        e.xy = flat(&c.st.tip_in_c);
        let up = (self.z + OUT * self.t).min(c.st.tip_in_c.p[2] + AHEAD);
        e.put(c, e.xy, up, [0.0; 2], k, None);
        self.t += DT_CTRL;
        let depth = e.depth(c);
        if depth < -CLEAR {
            return Some(e.back(c, "out again".into(), true));
        }
        (self.t > OUT_TIME).then(|| c.fail(Reason::Jammed, format!("does not come out again, {:.1} mm deep", 1e3 * depth)))
    }
}

pub struct Release {
    t: f64,
    at: Pose,
    up: Option<Line>,
    posture: [f64; 7],
}

impl Release {
    pub fn new<R>(c: &Ctx<R>, posture: [f64; 7]) -> Release {
        Release { t: 0.0, at: c.st.tool, up: None, posture }
    }

    pub fn tick<R: Rig>(&mut self, c: &mut Ctx<R>, opening: f64) -> Step {
        c.w.releasing = true;
        self.t += DT_CTRL;
        *c.grip = [opening + 0.026, GRIP_FORCE];
        let (to, v) = match &mut self.up {
            Some(l) => l.tick(),
            None => (self.at, [0.0; 6]),
        };
        c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
        let Some(up) = &self.up else {
            let wider = c.s.grip_open - opening;
            if wider > 0.012 || self.t > 0.6 && wider > 0.003 {
                c.arm.set_load(None);
                let from = c.st.tool;
                let rise = 2.0 * c.arm.cap(0.5 * RISE);
                self.up = Some(Line::new(from, Pose { p: v3::add(from.p, v3::scale(from.axis(2), -0.07)), q: from.q }, rise));
            } else if self.t > c.arm.stuck() {
                return c.fail(Reason::Slipped, "the fingers do not open");
            }
            return Step::Go;
        };
        if !up.over(0.0) {
            return Step::Go;
        }
        c.w.releasing = false;
        Step::Done
    }
}

/// The part is where the goal wants it: remember where, how that showed, and what was learnt about the feature.
pub struct Seat {
    part: Pose,
    /// C where it really is, or as far as the part tells
    pub mate: Pose,
    /// of `mate`, along x or y
    pub sigma: f64,
    felt: bool,
    pub depth: f64,
    pub force: f64,
}

impl Seat {
    pub fn here<R: Rig>(c: &Ctx<R>, e: &Entry<R>) -> Seat {
        // not from the state, the tip may have been corrected in this tick
        let part = c.st.tool * e.tip;
        let at = e.frame.inv().apply(part.p);
        let mate = Pose { p: e.frame.apply([at[0], at[1], e.face]), q: e.frame.q };
        let known = e.feel.as_ref().map_or(c.w.features[e.goal.feature].band, |f| f.mate().1);
        // it leans on one side of its play, and with a tip longer than told friction looks like a shift
        let shift = FRICTION * c.w.held.map_or(0.0, |h| h.axial);
        let sigma = fm::hypot(fm::hypot(known, 0.5 * e.play()), shift);
        Seat { part, mate, sigma, felt: e.corrected, depth: e.face - at[2], force: c.st.w_ext_c[2] }
    }

    pub fn keep<R>(&self, c: &mut Ctx<R>, goal: Goal) {
        let t = c.w.t;
        if self.felt {
            c.w.features[goal.feature].found(t, self.mate, 0.8e-3);
        }
        c.w.parts[goal.part].found(t, self.part, 0.8e-3);
        c.w.held = None;
        c.w.set_done(goal);
    }
}
