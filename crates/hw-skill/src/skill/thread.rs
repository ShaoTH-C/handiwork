//! A nut onto a bolt: clockwise under a light press, a new grip on the hexagon when the wrist runs out.

use super::fit::{Entry, Release, Seat};
use super::{about_z, Ctx, Reason, Rig, Skill, Step, CARRY, GRIP_FORCE};
use crate::contact::{add, scale, sub, V2};
use crate::manifest::Goal;
use hw_types::{fm, Payload, Pose, DT_CTRL};
use std::f64::consts::PI;

/// turn of the hand against the radius from the base, joint 7 is near its lower end there
pub const START: f64 = 215.0 / 180.0 * PI;
const PRESS: f64 = 5.0;
/// hardly any stiffness against leaning, the thread levels the nut
const SOFT: [f64; 6] = [200.0, 200.0, 0.0, 5.0, 5.0, 50.0];
const SETTLE: f64 = 0.35;
const PACE: f64 = 0.01;
const RATE: f64 = 2.2;
const RAMP: f64 = 10.0;
const TRAIL: f64 = 0.025;
const TORQUE: f64 = 0.5;
/// turns, with less of the thread in the nut it can lean by a degree
const ENGAGED: f64 = 0.85;
/// left over at the ends of joint 7, the retreat turns it on a little
const SPARE: [f64; 2] = [0.1, 0.2];
const HEXAGON: f64 = PI / 3.0;
const WIDER: f64 = 0.026;
const CLOSING: f64 = 0.1;
const GENTLE: f64 = 0.03;
const MARKS: usize = 18;

enum Phase {
    Find,
    Turn,
    Open(f64),
    Swing { goal: f64, at: f64 },
    Close(f64),
    Back(f64),
    Settle(f64),
    Let(Release, Seat),
}

/// The nut turns about the bolt, so the way of the believed tip tells where both really are.
#[derive(Default)]
struct Circle {
    n: f64,
    /// sums of e = exp(i yaw), of the tip p, and of p / e
    e: V2,
    p: V2,
    back: V2,
}

impl Circle {
    fn add(&mut self, tip: &Pose) {
        let (x, p) = (tip.axis(0), tip.p);
        self.n += 1.0;
        self.e = add(self.e, [x[0], x[1]]);
        self.p = add(self.p, [p[0], p[1]]);
        self.back = add(self.back, [x[0] * p[0] + x[1] * p[1], x[0] * p[1] - x[1] * p[0]]);
    }

    /// Axis of the bolt in the tip frame, once the arc is long enough.
    fn centre(&self) -> Option<V2> {
        let (n, e, p) = (self.n, self.e, self.p);
        let wide = n - (e[0] * e[0] + e[1] * e[1]) / n;
        let d = [(e[0] * p[0] + e[1] * p[1]) / n - self.back[0], (e[0] * p[1] - e[1] * p[0]) / n - self.back[1]];
        (wide > 0.2 * n).then(|| scale(d, 1.0 / wide))
    }
}

pub struct Thread<R: Rig> {
    e: Entry<R>,
    phase: Phase,
    circle: Circle,
    /// `tip` comes from the way it went around the bolt
    centred: bool,
    losses: u32,
    rate: f64,
    /// forward since the start or the last jam, and the depth on the way
    turned: f64,
    marks: Vec<f64>,
    next: f64,
    yaw: Option<f64>,
    hard: f64,
    jams: u32,
    nut: Pose,
    load: Option<Payload>,
}

fn yaw(p: &Pose) -> f64 {
    let x = p.axis(0);
    fm::atan2(x[1], x[0])
}

/// The posture of the approach, but the wrist is free to go on.
fn elbow<R: Rig>(e: &Entry<R>, c: &Ctx<R>) -> [f64; 7] {
    let mut q = e.posture;
    q[6] = c.s.q[6];
    q
}

impl<R: Rig> Thread<R> {
    pub fn new(c: &Ctx<R>, goal: Goal) -> Thread<R> {
        Thread {
            e: Entry::new(c, goal),
            phase: Phase::Find,
            circle: Circle::default(),
            centred: false,
            losses: 0,
            rate: 0.0,
            turned: 0.0,
            marks: vec![],
            next: 0.0,
            yaw: None,
            hard: 0.0,
            jams: 0,
            nut: Pose::IDENTITY,
            load: None,
        }
    }

    fn begin(&mut self) {
        self.phase = Phase::Turn;
        self.circle = Circle::default();
        self.turned = 0.0;
        self.go_on();
    }

    fn go_on(&mut self) {
        self.phase = Phase::Turn;
        self.rate = 0.0;
        self.marks.clear();
        self.next = self.turned;
        self.yaw = None;
        self.hard = 0.0;
    }

    fn lost(&mut self, c: &mut Ctx<R>, why: String) -> Step {
        self.losses += 1;
        if self.losses > 3 && !c.blind() {
            return c.fail(Reason::Lost, format!("{why}, {} times", self.losses));
        }
        c.why(why);
        self.e.restart();
        self.phase = Phase::Find;
        Step::Go
    }

    fn turn(&mut self, c: &mut Ctx<R>, rate: f64, force: f64) {
        self.rate += (rate - self.rate).clamp(-RAMP * DT_CTRL, RAMP * DT_CTRL);
        let e = &mut self.e;
        e.yaw += self.rate * DT_CTRL;
        let at = c.st.tip_in_c.p;
        e.xy = add(e.xy, scale(sub([at[0], at[1]], e.xy), DT_CTRL / TRAIL));
        let to = Pose { p: [e.xy[0], e.xy[1], 0.0], q: e.stance([0.0; 2]).q };
        let posture = elbow(e, c);
        c.task(e.frame, e.tip, to, [0.0, 0.0, PACE, 0.0, 0.0, self.rate], SOFT, Some(force), posture);
    }

    fn around(&self, c: &mut Ctx<R>, a: f64, rate: f64) {
        c.task(self.e.frame, self.e.tip, self.nut * about_z(a), [0.0, 0.0, 0.0, 0.0, 0.0, rate], CARRY, None, elbow(&self.e, c));
    }

    fn centre(&mut self) -> Pose {
        let d = self.circle.centre();
        self.centred |= d.is_some();
        let d = d.unwrap_or_default();
        let shift = Pose { p: [d[0], d[1], 0.0], ..Pose::IDENTITY };
        self.circle = Circle::default();
        self.e.tip = self.e.tip * shift;
        shift
    }

    fn gain(&self) -> Option<f64> {
        let n = self.marks.len();
        (n > MARKS).then(|| self.marks[n - 1] - self.marks[n - 1 - MARKS])
    }
}

impl<R: Rig> Skill<R> for Thread<R> {
    fn tick(&mut self, c: &mut Ctx<R>) -> Step {
        let opening = c.w.held.map_or(0.0, |h| h.opening);
        if let Phase::Let(r, seat) = &mut self.phase {
            let step = r.tick(c, opening);
            if !matches!(step, Step::Done) {
                return step;
            }
            seat.keep(c, self.e.goal);
            c.why(format!("{:.1} mm down the bolt, hand off", 1e3 * seat.depth));
            return Step::Done;
        }
        if let Phase::Find = self.phase {
            return match self.e.tick(c) {
                Step::Done => {
                    self.begin();
                    Step::Go
                }
                s => s,
            };
        }
        if c.w.held.is_none() {
            return Step::Fail(Reason::Slipped);
        }
        self.e.watch(c);
        let bolt = &c.m.fixtures[self.e.goal.feature];
        let pitch = bolt.helix.map_or(0.0, |h| h.pitch);
        let ends = c.arm.wrist();
        let (low, high) = (ends[0] + SPARE[0], ends[1] - SPARE[1]);
        match self.phase {
            Phase::Turn => {
                self.turn(c, -RATE, PRESS);
                let now = yaw(&c.st.tip_in_c);
                if let Some(was) = self.yaw.replace(now) {
                    let step = was - now;
                    self.turned += step - 2.0 * PI * (step / (2.0 * PI)).round();
                }
                let depth = self.e.depth(c);
                if self.turned >= self.next {
                    self.next += 0.5 * PI / MARKS as f64;
                    self.marks.push(depth);
                    if self.turned > 0.5 {
                        self.circle.add(&c.st.tip_in_c);
                    }
                }
                self.hard = if c.st.w_ext_c[5].abs() > TORQUE { self.hard + DT_CTRL } else { 0.0 };
                // without a touch the height of the bolt is what the camera says
                let doubt = if self.e.feel.is_some() { 0.3e-3 } else { 2.3e-3f64.max(0.3e-3 + self.e.doubt(c)) };
                let on = self.gain().is_some_and(|g| (4.0 * g / pitch - 1.0).abs() < 0.25);
                let deepest = bolt.engage_depth + pitch * self.turned.max(0.0) / (2.0 * PI);
                let (mm, turns) = (1e3 * depth, self.turned / (2.0 * PI));
                if depth > deepest + doubt + 1.5e-3 {
                    return self.lost(c, format!("{mm:.1} mm deep after {turns:.1} turns, no thread does that"));
                }
                if self.turned > 7.0 * PI {
                    return self.lost(c, format!("{turns:.1} turns without a thread"));
                }
                if self.hard > 0.05 {
                    self.jams += 1;
                    let how = format!("{:.1} N m against the turn at {mm:.1} mm", c.st.w_ext_c[5].abs());
                    if self.jams > 3 {
                        return c.fail(Reason::CrossThread, format!("{how}, {} times", self.jams));
                    }
                    c.why(how);
                    self.phase = Phase::Back(PI);
                } else if on && depth > bolt.engage_depth + ENGAGED * pitch + doubt {
                    self.centre();
                    self.phase = Phase::Settle(0.0);
                } else if c.s.q[6] > high {
                    c.why(format!("wrist at {:.2} rad", c.s.q[6]));
                    self.nut = c.st.tip_in_c * self.centre();
                    self.phase = Phase::Open(0.0);
                }
            }
            Phase::Settle(t) => {
                self.turn(c, 0.0, 1.5 * PRESS);
                self.phase = Phase::Settle(t + DT_CTRL);
                if t > SETTLE {
                    let mut seat = Seat::here(c, &self.e);
                    if self.centred {
                        seat.sigma = 0.5 * self.e.rim.clearance();
                    }
                    let on = (seat.depth - bolt.engage_depth) / pitch;
                    c.why(format!("{on:.2} turns on the thread, {:.1} mm deep", 1e3 * seat.depth));
                    self.phase = Phase::Let(Release::new(c, elbow(&self.e, c)), seat);
                }
            }
            Phase::Back(left) => {
                self.turn(c, RATE, 0.4 * PRESS);
                self.phase = Phase::Back(left - RATE * DT_CTRL);
                if left < 0.0 || c.s.q[6] < low {
                    c.why(format!("{:.0} deg back", (PI - left).to_degrees()));
                    self.begin();
                }
            }
            Phase::Open(t) => {
                c.w.releasing = true;
                *c.grip = [opening + WIDER, GRIP_FORCE];
                self.around(c, 0.0, 0.0);
                self.phase = Phase::Open(t + DT_CTRL);
                if c.s.grip_open > opening + 0.6 * WIDER {
                    self.load = c.arm.load();
                    c.arm.set_load(None);
                    self.rate = 0.0;
                    self.phase = Phase::Swing { goal: ((c.s.q[6] - low) / HEXAGON).floor() * HEXAGON, at: 0.0 };
                } else if t > c.arm.stuck() {
                    return c.fail(Reason::Slipped, "the fingers do not open");
                }
            }
            Phase::Swing { goal, at } => {
                let left = goal - at;
                self.rate = (self.rate + RAMP * DT_CTRL).min(RATE).min((2.0 * RAMP * left).sqrt());
                let at = at + self.rate * DT_CTRL;
                self.around(c, at, self.rate);
                self.phase = Phase::Swing { goal, at };
                let mut tip = self.e.tip * about_z(-at);
                if left < 1e-3 {
                    tip = self.e.tip * about_z(-goal);
                    self.e.tip = tip;
                    self.phase = Phase::Close(opening + WIDER);
                }
                if let Some(h) = &mut c.w.held {
                    h.tip = tip;
                }
            }
            Phase::Close(open) => {
                let shut = opening - 0.016;
                *c.grip = [open.max(shut), GRIP_FORCE];
                self.around(c, 0.0, 0.0);
                let speed = if (open - opening).abs() < 3e-3 { GENTLE } else { CLOSING };
                self.phase = Phase::Close(open - speed * DT_CTRL);
                if open < shut - CLOSING * c.arm.stuck() {
                    return c.fail(Reason::Slipped, "the fingers do not close");
                }
                if open < shut && c.s.grip_open < opening + 3e-3 {
                    *c.grip = [0.0, GRIP_FORCE];
                    c.w.releasing = false;
                    c.arm.set_load(self.load);
                    self.e.yaw = yaw(&self.nut);
                    self.e.xy = [self.nut.p[0], self.nut.p[1]];
                    c.why(format!("wrist back at {:.2} rad", c.s.q[6]));
                    self.go_on();
                }
            }
            _ => {}
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        match &self.phase {
            Phase::Find => self.e.phase(),
            Phase::Turn | Phase::Settle(_) => (5, "turn"),
            Phase::Open(_) | Phase::Swing { .. } | Phase::Close(_) => (6, "regrip"),
            Phase::Let(..) => (7, "release"),
            Phase::Back(_) => (8, "back out"),
        }
    }

    fn entry(&self) -> Option<&Entry<R>> {
        Some(&self.e)
    }

    fn seat(&self) -> Option<&Seat> {
        if let Phase::Let(_, seat) = &self.phase {
            Some(seat)
        } else {
            None
        }
    }
}
