//! A peg into a hole.

use super::fit::{Entry, Out, Proof, Release, Seat, Verdict, SOFT};
use super::{Ctx, Reason, Rig, Skill, Step};
use crate::contact::scale;
use crate::manifest::Goal;
use hw_types::{fm, DT_CTRL};
use std::f64::consts::PI;

const PUSH: f64 = 13.0;
const SEAT_TOL: f64 = 1e-3;
/// speed at the bottom and far from it, m/s; time to slow down
const LANDING: f64 = 0.008;
const FASTEST: f64 = 0.05;
const BRAKE: f64 = 0.1;
const STUCK: f64 = 0.3;
const BACK_OFF: f64 = 2e-3;
const BACK_TIME: f64 = 0.35;

enum Phase {
    Find,
    Push(f64),
    Back {
        t: f64,
        z: f64,
    },
    /// the force it was seated with
    Check(Proof, f64),
    Out(Out),
    Let(Release, Seat),
}

pub struct Insert<R: Rig> {
    e: Entry<R>,
    phase: Phase,
    jams: u32,
}

impl<R: Rig> Insert<R> {
    pub fn new(c: &Ctx<R>, goal: Goal) -> Insert<R> {
        Insert { e: Entry::new(c, goal), phase: Phase::Find, jams: 0 }
    }
}

impl<R: Rig> Skill<R> for Insert<R> {
    fn tick(&mut self, c: &mut Ctx<R>) -> Step {
        if let Phase::Let(r, seat) = &mut self.phase {
            let opening = c.w.held.map_or(0.0, |h| h.opening);
            let step = r.tick(c, opening);
            if !matches!(step, Step::Done) {
                return step;
            }
            seat.keep(c, self.e.goal);
            c.why(format!("{:.1} mm deep under {:.0} N, hand off", 1e3 * seat.depth, seat.force));
            return Step::Done;
        }
        if let Phase::Find = self.phase {
            return match self.e.tick(c) {
                Step::Done => {
                    self.phase = Phase::Push(0.0);
                    self.e.stir();
                    Step::Go
                }
                s => s,
            };
        }
        if c.w.held.is_none() {
            return Step::Fail(Reason::Slipped);
        }
        self.e.watch(c);
        let depth = self.e.depth(c);
        let mm = 1e3 * depth;
        let short = c.m.fixtures[self.e.goal.feature].seat_depth - SEAT_TOL - depth;
        let doubt = self.e.doubt(c);
        match &mut self.phase {
            Phase::Push(t) => {
                *t += DT_CTRL;
                // after a jam the axis circles a little to break the two contacts
                let wobble = if self.jams > 0 { 0.01 * (*t / 0.2).min(1.0) * (short / 5e-3).clamp(0.0, 1.0) } else { 0.0 };
                let (s, co) = fm::sin_cos(2.0 * PI * 2.5 * *t);
                self.e.pace = (LANDING + short / BRAKE).clamp(LANDING, c.arm.cap(FASTEST));
                self.e.press(c, scale([co, s], wobble), PUSH, SOFT);
                if short < -SEAT_TOL - 1.5e-3 - doubt {
                    (self.phase, self.jams) = (Phase::Find, 0);
                    return self.e.lose(c, format!("{mm:.1} mm deep, that is past the bottom"));
                }
                if short <= doubt && self.e.still() > 0.1 && c.st.w_ext_c[2] > 0.7 * PUSH {
                    let force = c.st.w_ext_c[2];
                    c.why(format!("{mm:.1} mm deep, {force:.0} N"));
                    self.phase = Phase::Check(Proof::new(c), force);
                } else if short > doubt && self.e.still() > STUCK {
                    self.jams += 1;
                    c.why(format!("still for {STUCK} s at {mm:.1} mm"));
                    if self.jams > 5 {
                        return c.fail(Reason::Jammed, format!("still for {STUCK} s at {mm:.1} mm, {} times", self.jams));
                    }
                    self.phase = Phase::Back { t: 0.0, z: c.st.tip_in_c.p[2] };
                }
            }
            Phase::Back { t, z } => {
                *t += DT_CTRL;
                let up = *z + BACK_OFF * (*t / BACK_TIME).min(1.0);
                let over = *t > BACK_TIME;
                let mut k = SOFT;
                k[2] = 1500.0;
                let xy = [c.st.tip_in_c.p[0], c.st.tip_in_c.p[1]];
                self.e.xy = xy;
                self.e.put(c, xy, up, [0.0; 2], k, None);
                if over {
                    c.why(format!("{:.1} mm back", 1e3 * BACK_OFF));
                    self.phase = Phase::Push(0.0);
                    self.e.stir();
                    if depth < 0.2e-3 {
                        (self.phase, self.jams) = (Phase::Find, 0);
                        return self.e.lose(c, "slid out again".into());
                    }
                }
            }
            Phase::Check(proof, force) => match proof.tick(c, &mut self.e) {
                Verdict::Open => {}
                Verdict::Holds(far) => {
                    c.why(format!("{:.1} mm of play", 1e3 * far));
                    let mut seat = Seat::here(c, &self.e);
                    seat.force = *force;
                    self.phase = Phase::Let(Release::new(c, self.e.posture), seat);
                }
                Verdict::Loose(out) => self.phase = Phase::Out(out),
            },
            Phase::Out(out) => {
                if let Some(step) = out.tick(c, &mut self.e) {
                    (self.phase, self.jams) = (Phase::Find, 0);
                    return step;
                }
            }
            _ => {}
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        match &self.phase {
            Phase::Find => self.e.phase(),
            Phase::Push(_) => (5, "push"),
            Phase::Back { .. } => (6, "back off"),
            Phase::Let(..) => (7, "release"),
            Phase::Check(..) => (8, "check"),
            Phase::Out(_) => (9, "lift"),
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
