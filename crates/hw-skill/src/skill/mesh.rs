//! A gear onto its shaft: down to the neighbour's teeth, turn until they let it drop, seat it.

use super::fit::{Entry, Out, Proof, Release, Seat, Verdict, SOFT};
use super::{Ctx, Reason, Rig, Skill, Step};
use crate::manifest::Goal;
use hw_types::DT_CTRL;
use std::f64::consts::PI;

const SLIDE: f64 = 8.0;
/// more would drag the neighbour along
const PRESS: f64 = 5.0;
const PUSH: f64 = 12.0;
const RATE: f64 = 0.5;
/// part of a tooth pitch to either side
const SWEEP: f64 = 0.6;
const DROP: f64 = 0.8e-3;
const SEAT_TOL: f64 = 1e-3;
const LANDING: f64 = 0.008;
const FASTEST: f64 = 0.05;
const BRAKE: f64 = 0.1;
const STUCK: f64 = 0.3;
const TWIST: f64 = 0.35;
const RESIST: f64 = 0.02;
const LIFT: f64 = 3e-3;
const LIFT_TIME: f64 = 0.3;

enum Phase {
    Find,
    Down,
    /// yaw where it began, sign of the first way, angle turned so far
    Turn {
        from: f64,
        side: f64,
        way: f64,
        rest: f64,
    },
    Push,
    /// yaw where it began, and what the neighbour resists with
    Check {
        proof: Proof,
        from: f64,
        torque: f64,
    },
    Out(Out),
    Lift {
        t: f64,
        z: f64,
    },
    Let(Release, Seat),
}

pub struct Mesh<R: Rig> {
    e: Entry<R>,
    phase: Phase,
    side: f64,
    tries: u32,
}

impl<R: Rig> Mesh<R> {
    pub fn new(c: &Ctx<R>, goal: Goal) -> Mesh<R> {
        Mesh { e: Entry::new(c, goal), phase: Phase::Find, side: 1.0, tries: 0 }
    }

    fn slide(&mut self, c: &mut Ctx<R>, room: f64, force: f64) {
        self.e.pace = (LANDING + room / BRAKE).clamp(LANDING, c.arm.cap(FASTEST));
        self.e.press(c, [0.0; 2], force, SOFT);
    }

    fn again(&mut self, c: &mut Ctx<R>, why: String) -> Step {
        self.tries += 1;
        self.side = -self.side;
        self.phase = Phase::Lift { t: 0.0, z: c.st.tip_in_c.p[2] };
        if self.tries > 5 {
            return c.fail(Reason::Jammed, format!("{why}, {} times", self.tries));
        }
        c.why(why);
        Step::Go
    }

    fn go(&mut self, phase: Phase) {
        self.phase = phase;
        self.e.stir();
    }

    fn alone(&self, c: &Ctx<R>) -> bool {
        c.m.fixtures[self.e.goal.feature].neighbours.is_empty()
    }

    fn down(&mut self, c: &Ctx<R>) {
        self.go(if self.alone(c) { Phase::Push } else { Phase::Down });
    }

    fn release(&mut self, c: &Ctx<R>) {
        self.phase = Phase::Let(Release::new(c, self.e.posture), Seat::here(c, &self.e));
    }
}

impl<R: Rig> Skill<R> for Mesh<R> {
    fn tick(&mut self, c: &mut Ctx<R>) -> Step {
        if let Phase::Let(r, seat) = &mut self.phase {
            let opening = c.w.held.map_or(0.0, |h| h.opening);
            let step = r.tick(c, opening);
            if !matches!(step, Step::Done) {
                return step;
            }
            seat.keep(c, self.e.goal);
            c.why(format!("{:.1} mm deep, hand off", 1e3 * seat.depth));
            return Step::Done;
        }
        if let Phase::Find = self.phase {
            return match self.e.tick(c) {
                Step::Done => {
                    self.down(c);
                    Step::Go
                }
                s => s,
            };
        }
        if c.w.held.is_none() {
            return Step::Fail(Reason::Slipped);
        }
        self.e.watch(c);
        let (shaft, gear) = (&c.m.fixtures[self.e.goal.feature], &c.m.parts[self.e.goal.part]);
        let pitch = 2.0 * PI / f64::from(gear.teeth);
        let depth = self.e.depth(c);
        let mm = 1e3 * depth;
        let short = shaft.seat_depth - SEAT_TOL - depth;
        // the neighbour is as wide and stands on the same level
        let above = shaft.seat_depth - gear.width - depth;
        let doubt = self.e.doubt(c);
        match &mut self.phase {
            Phase::Down => {
                self.slide(c, above - 1e-3, SLIDE);
                if above < -3e-3 - doubt {
                    c.why(format!("{mm:.1} mm deep, past the teeth"));
                    self.go(Phase::Push);
                } else if above < 3e-3 + doubt && self.e.still() > 0.1 {
                    c.why(format!("on the teeth at {mm:.1} mm"));
                    self.go(Phase::Turn { from: self.e.yaw, side: self.side, way: 0.0, rest: depth });
                } else if self.e.still() > STUCK {
                    return self.again(c, format!("still for {STUCK} s at {mm:.1} mm"));
                }
            }
            &mut Phase::Turn { from, side, way, rest } => {
                let ends = SWEEP * pitch;
                self.e.yaw = from + side * if way < ends { way } else { 2.0 * ends - way };
                self.slide(c, 0.0, PRESS);
                if depth > rest + DROP {
                    c.why(format!("dropped by {:.1} mm after {:.0} deg", mm - 1e3 * rest, way.to_degrees()));
                    self.go(Phase::Push);
                } else if way > 3.0 * ends {
                    return self.again(c, format!("no gap within {SWEEP} of a pitch"));
                } else {
                    self.phase = Phase::Turn { from, side, way: way + RATE * DT_CTRL, rest };
                }
            }
            Phase::Push => {
                self.slide(c, short, PUSH);
                if short < -SEAT_TOL - 1.5e-3 - doubt {
                    self.phase = Phase::Find;
                    return self.e.lose(c, format!("{mm:.1} mm deep, that is past the seat"));
                }
                let force = c.st.w_ext_c[2];
                if short <= doubt && self.e.still() > 0.1 && force > 0.7 * PUSH {
                    c.why(format!("{mm:.1} mm deep, {force:.0} N"));
                    self.go(Phase::Check { proof: Proof::new(c), from: self.e.yaw, torque: 0.0 });
                } else if short > doubt && self.e.still() > STUCK {
                    return self.again(c, format!("still for {STUCK} s at {mm:.1} mm"));
                }
            }
            Phase::Check { proof, from, torque } => {
                let far = match proof.tick(c, &mut self.e) {
                    Verdict::Open => return Step::Go,
                    Verdict::Holds(far) => far,
                    Verdict::Loose(out) => {
                        self.phase = Phase::Out(out);
                        return Step::Go;
                    }
                };
                let play = format!("{:.1} mm of play", 1e3 * far);
                if shaft.neighbours.is_empty() {
                    c.why(play);
                    self.release(c);
                    return Step::Go;
                }
                self.e.yaw += RATE * DT_CTRL;
                *torque += (c.st.w_ext_c[5].abs() - *torque) * DT_CTRL / 0.05;
                if self.e.yaw - *from > TWIST * pitch {
                    let how = format!("{play}, {torque:.2} N m from the neighbour");
                    if *torque < RESIST {
                        return c.fail(Reason::Lost, how);
                    }
                    c.why(how);
                    self.release(c);
                }
            }
            Phase::Out(out) => {
                if let Some(step) = out.tick(c, &mut self.e) {
                    self.phase = Phase::Find;
                    return step;
                }
            }
            &mut Phase::Lift { t, z } => {
                let mut k = SOFT;
                k[2] = 1500.0;
                let xy = [c.st.tip_in_c.p[0], c.st.tip_in_c.p[1]];
                self.e.xy = xy;
                self.e.put(c, xy, z + LIFT * (t / LIFT_TIME).min(1.0), [0.0; 2], k, None);
                self.phase = Phase::Lift { t: t + DT_CTRL, z };
                if t > LIFT_TIME {
                    c.why(format!("{:.0} mm up", 1e3 * LIFT));
                    self.down(c);
                }
            }
            _ => {}
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        match &self.phase {
            Phase::Find => self.e.phase(),
            Phase::Down => (5, "down"),
            Phase::Turn { .. } => (6, "turn"),
            Phase::Push => (7, "push"),
            Phase::Check { .. } => (8, "twist"),
            Phase::Let(..) => (9, "release"),
            Phase::Lift { .. } | Phase::Out(_) => (10, "lift"),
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
