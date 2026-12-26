//! Choose a grasp, close on the part, lift it and weigh it.

use super::{thread, Ctx, Line, Move, Reason, Skill, Step, CARRY, GRIP_FORCE, OPEN};
use crate::contact::{add, centre_of_pressure, norm, scale, V2};
use crate::manifest::{Goal, PartKind, Pred};
use crate::world::Held;
use hw_plan::Box3;
use hw_types::{fm, v3, Payload, Pose, DT_CTRL};
use std::f64::consts::PI;

const ABOVE: f64 = 0.06;
const LIFT: f64 = 0.04;
const CLOSING: f64 = 0.1;
const WIDTH_TOL: f64 = 1.5e-3;
const LEANING: f64 = 12e-3;
/// camera error from which on a part may stand beside the pads
const WIDE: f64 = 7e-3;
/// a touch from above with closed fingers, N and m/s
const TAP: f64 = 3.0;
const TAP_PACE: f64 = 0.01;
const NEAR: f64 = 5e-3;
const CLEAR: f64 = 0.015;
const ENOUGH: usize = 6;
/// finger tip below T, half width of a finger, thickness of a finger
const FINGER: [f64; 3] = [0.0085, 0.0105, 0.014];
/// palm: nearest face from T, half sizes across and along the closing axis
const PALM: [f64; 3] = [0.036, 0.033, 0.103];

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    /// T in W when closing
    pub tool: Pose,
    pub tip: Pose,
    pub opening: f64,
}

/// Smallest gap between the hand and the table or a box, for a tool pointing down.
fn room(tool: &Pose, opening: f64, boxes: &[Box3]) -> f64 {
    let mut gap = f64::INFINITY;
    let mut point = |p: [f64; 3], margin: f64| {
        let w = tool.apply(p);
        let mut z = w[2];
        for b in boxes {
            let q = b.pose.inv().apply(w);
            if q[0].abs() < b.half[0] + 2e-3 && q[1].abs() < b.half[1] + 2e-3 {
                z = z.min(q[2] - b.half[2]);
            }
        }
        gap = gap.min(z - margin);
    };
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for thick in [0.0, FINGER[2]] {
                point([x * FINGER[1], y * (0.5 * opening + thick), FINGER[0]], 1e-3);
            }
            point([x * PALM[1], y * PALM[2], -PALM[0]], 8e-3);
            point([x * PALM[1], 0.0, -PALM[0]], 8e-3);
        }
    }
    gap
}

/// Angle from pointing straight down, and turn of the hand about it against the wanted angle to the radius from the base.
fn strain(tool: &Pose, wanted: f64) -> f64 {
    let z = tool.axis(2);
    let x = tool.axis(0);
    let radial = fm::atan2(tool.p[1], tool.p[0]);
    let turn = fm::atan2(x[1], x[0]) - radial - wanted;
    let turn = turn - 2.0 * PI * (turn / (2.0 * PI)).round();
    fm::acos((-z[2]).clamp(-1.0, 1.0)) + 0.3 * turn.abs()
}

/// Strain and yaw of the tip in C for every way the tool can hold the part in the feature, best first.
pub fn at_goal(c: &Ctx, goal: &Goal, tip: &Pose, opening: f64, turns: usize, boxes: &[Box3]) -> Vec<(f64, f64)> {
    let (Some(feature), Some(board)) = (c.w.features.get(goal.feature), c.board()) else { return vec![] };
    let own = board.inv().apply(feature.pose.p);
    let others: Vec<Box3> =
        c.m.obstacles
            .iter()
            .zip(boxes)
            .filter(|(o, _)| (o.pose.p[0] - own[0]).abs() > 0.02 || (o.pose.p[1] - own[1]).abs() > 0.02)
            .map(|(_, b)| *b)
            .collect();
    let depth = c.m.fixtures[goal.feature].seat_depth;
    let wanted = if goal.pred == Pred::Threaded { thread::START } else { 0.0 };
    let mut all: Vec<(f64, f64, Pose)> = (0..turns)
        .map(|k| {
            let yaw = 2.0 * PI * k as f64 / turns as f64;
            let seat = Pose::from_axis_angle([0.0, 0.0, -depth], [0.0, 0.0, 1.0], yaw);
            let tool = feature.pose * seat * tip.inv();
            (strain(&tool, wanted), yaw, tool)
        })
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let home = c.arm.model.home;
    all.retain(|(_, _, t)| room(t, opening + 0.02, &others) > 0.0 && c.arm.ik(t, &home, &home).is_ok());
    all.iter().map(|(s, yaw, _)| (*s, *yaw)).collect()
}

/// The believed pose, straightened: a part stands on something, or lies on the table.
fn settled(p: &Pose, radius: f64) -> Pose {
    let z = p.axis(2);
    let up = if z[2] > 0.94 {
        [0.0, 0.0, 1.0]
    } else if z[2].abs() < 0.2 {
        v3::unit([z[0], z[1], 0.0])
    } else {
        return *p;
    };
    let turn = v3::cross(z, up);
    let s = v3::norm(turn);
    let q =
        Pose::from_axis_angle([0.0; 3], if s > 1e-9 { turn } else { [1.0, 0.0, 0.0] }, fm::asin(s.min(1.0))) * Pose { p: [0.0; 3], q: p.q };
    let height = if up[2] > 0.5 {
        if p.p[2] < 6e-3 {
            0.0
        } else {
            p.p[2]
        }
    } else if p.p[2] < radius + 6e-3 {
        radius
    } else {
        p.p[2]
    };
    Pose { p: [p.p[0], p.p[1], height], q: q.q }
}

fn choose(c: &Ctx, part: usize, goal: &Goal) -> Vec<Choice> {
    let p = &c.m.parts[part];
    let at = settled(&c.w.parts[part].pose, p.outer_radius);
    let Some(boxes) = c.boxes() else { return vec![] };
    let round = p.kind != PartKind::Nut;
    let down = at.rotate_inv([0.0, 0.0, -1.0]);
    let lying = at.axis(2)[2].abs() < 0.7;
    let mut all: Vec<(f64, Pose, f64)> = vec![];
    for g in &p.grasp {
        let spin = if lying && round {
            let z = g.pose.axis(2);
            if fm::hypot(z[0], z[1]) < 0.1 {
                continue;
            }
            fm::atan2(down[1], down[0]) - fm::atan2(z[1], z[0])
        } else {
            0.0
        };
        let spins = if round && !lying { 4 } else { 1 };
        for k in 0..spins {
            let turn = Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], spin + f64::from(k) * PI / 16.0);
            let mut tool = at * turn * g.pose;
            if tool.axis(2)[2] > -0.5 {
                continue;
            }
            // back off along the approach until the finger tips clear the ground
            let gap = room(&tool, OPEN, &boxes);
            let back = (-gap / -tool.axis(2)[2]).max(0.0);
            if back > 0.0105 {
                continue;
            }
            tool.p = v3::sub(tool.p, v3::scale(tool.axis(2), back));
            all.push((strain(&tool, 0.0) + 20.0 * back, tool, g.opening));
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let home = c.arm.model.home;
    let turns = if round { 16 } else { 24 };
    let mut good: Vec<(f64, Choice)> = vec![];
    for (s, tool, opening) in all {
        if good.len() == ENOUGH {
            break;
        }
        // on a lying part all turns of a grasp come out the same
        let same = |g: &Choice| v3::norm(v3::sub(g.tool.p, tool.p)) < 1e-3 && v3::norm(g.tool.rot_error(&tool)) < 1e-2;
        if good.iter().any(|g| same(&g.1)) {
            continue;
        }
        if c.arm.ik(&tool, &home, &home).is_err() {
            continue;
        }
        let tip = tool.inv() * at;
        if let Some((later, _)) = at_goal(c, goal, &tip, opening, turns, &boxes).first() {
            good.push((s + later, Choice { tool, tip, opening }));
        }
    }
    good.sort_by(|a, b| b.0.total_cmp(&a.0));
    good.iter().map(|g| g.1).collect()
}

fn wide(is: f64, wanted: f64) -> String {
    format!("fingers at {:.1} mm, the part is {:.1} mm wide", 1e3 * is, 1e3 * wanted)
}

enum Phase {
    Look(f64),
    Go(Move),
    Down(Line),
    Close { t: f64, open: f64, still: f64 },
    Near(Line),
    Tap { t: f64, sum: V2 },
    Back(Line),
    Lift(Line),
    Weigh { t: f64, sum: f64 },
}

pub struct Pick {
    part: usize,
    goal: Goal,
    phase: Phase,
    choice: Option<Choice>,
    others: Vec<Choice>,
    tap: bool,
    tapped: bool,
    beside: f64,
    got: Option<Held>,
    posture: [f64; 7],
}

impl Pick {
    pub fn new(part: usize, goal: Goal) -> Pick {
        Pick {
            part,
            goal,
            phase: Phase::Look(0.0),
            choice: None,
            others: vec![],
            tap: false,
            tapped: false,
            beside: 0.0,
            got: None,
            posture: [0.0; 7],
        }
    }

    fn next(&mut self, c: &Ctx) -> Option<Move> {
        self.choice = self.others.pop();
        let g = self.choice?.tool;
        self.tap = !self.tapped && g.axis(2)[2] < -0.99 && c.m.parts[self.part].kind != PartKind::Nut && c.w.parts[self.part].band > WIDE;
        Some(Move::to(c, Pose { p: v3::sub(g.p, v3::scale(g.axis(2), ABOVE)), q: g.q }, 0.0))
    }

    fn still(&self, c: &mut Ctx, at: Pose) {
        c.task(Pose::IDENTITY, Pose::IDENTITY, at, [0.0; 6], CARRY, None, self.posture);
    }

    /// The part in the hand, corrected by what the pads force it to.
    fn grasped(&self, c: &Ctx, g: &Choice) -> Held {
        let o = &c.w.parts[self.part];
        let lying = (g.tool * g.tip).axis(2)[2].abs() < 0.7;
        let tool = c.st.tool;
        let mut tip = tool.inv() * (g.tool * g.tip);
        tip.p[1] = 0.0;
        let z = tip.axis(2);
        let flat = v3::unit([z[0], 0.0, z[2]]);
        tip.q = (Pose::from_rotvec([0.0; 3], v3::cross(z, flat)) * Pose { p: [0.0; 3], q: tip.q }).q;
        let across = if self.tapped { 0.2 * g.opening } else { (o.band / 3f64.sqrt()).max(0.2e-3) };
        Held {
            part: self.part,
            tip,
            sigma: [if lying { 0.3e-3 } else { across }, 0.3e-3],
            axial: if lying { o.band + 1e-3 } else { 1e-3 },
            opening: g.opening,
        }
    }
}

impl Skill for Pick {
    fn tick(&mut self, c: &mut Ctx) -> Step {
        let choice = self.choice;
        let next = match (&mut self.phase, choice) {
            (Phase::Look(t), _) => {
                if *t == 0.0 {
                    self.posture = c.s.q;
                    if c.w.doubt {
                        c.w.doubt = false;
                        *c.look = true;
                        c.w.look();
                    }
                }
                *t += DT_CTRL;
                *c.sp = hw_types::Setpoint::Joint { q: self.posture, qd: [0.0; 7], qdd: [0.0; 7] };
                *c.grip = [OPEN, GRIP_FORCE];
                if !c.w.fresh() || !c.w.parts[self.part].seen {
                    return if *t > 2.0 { c.fail(Reason::Lost, "the camera does not see it") } else { Step::Go };
                }
                self.others = choose(c, self.part, &self.goal);
                c.arm.set_payload(None);
                c.why(format!("{} grasps work here and at the goal", self.others.len()));
                match self.next(c) {
                    Some(m) => Some(Phase::Go(m)),
                    None => return c.fail(Reason::Unreachable, "no grasp works here and at the goal"),
                }
            }
            (Phase::Go(m), Some(g)) => match m.tick(c) {
                Ok(true) => {
                    self.posture = m.end(c.s.q);
                    c.arm.bias_wrench();
                    c.why(format!("{:.0} mm above the grasp", 1e3 * ABOVE));
                    Some(if self.tap {
                        let top = (g.tool * g.tip).p[2] + c.m.parts[self.part].height;
                        let over = Pose { p: [g.tool.p[0], g.tool.p[1], top + FINGER[0] + NEAR], q: g.tool.q };
                        Phase::Near(Line::new(c.st.tool, over, 0.25))
                    } else {
                        Phase::Down(Line::new(c.st.tool, g.tool, 0.25))
                    })
                }
                Ok(false) => {
                    *c.grip = [if self.tap { 0.0 } else { OPEN }, GRIP_FORCE];
                    None
                }
                Err(e) => match self.next(c) {
                    Some(m) => Some(Phase::Go(m)),
                    None => return Step::Fail(e),
                },
            },
            (Phase::Down(l), _) => {
                let (to, v) = l.tick();
                c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
                let force = v3::norm([c.st.w_ext_c[0], c.st.w_ext_c[1], c.st.w_ext_c[2]]);
                if force > 12.0 {
                    return c.fail(Reason::Lost, format!("{force:.0} N on the way down"));
                }
                l.over(0.05).then(|| {
                    c.why("at the grasp");
                    Phase::Close { t: 0.0, open: OPEN, still: 0.0 }
                })
            }
            (Phase::Close { t, open, still }, Some(g)) => {
                *t += DT_CTRL;
                *open = (*open - CLOSING * DT_CTRL).max(0.0);
                *c.grip = [*open, GRIP_FORCE];
                let squeezed = *open < g.opening - 0.014 && c.s.grip_open - *open > 0.011;
                *still = if squeezed || *open == 0.0 { *still + DT_CTRL } else { 0.0 };
                let done = *still > 0.08;
                let width = c.s.grip_open;
                self.still(c, g.tool);
                if done {
                    // thinner between the edges of the pads, thicker while it leans
                    if width > g.opening + LEANING || width < 0.6 * g.opening {
                        *c.grip = [OPEN, GRIP_FORCE];
                        return c.fail(Reason::EmptyGrasp, wide(width, g.opening));
                    }
                    c.why(format!("fingers stop at {:.1} mm", 1e3 * width));
                    *c.grip = [0.0, GRIP_FORCE];
                    self.got = Some(self.grasped(c, &g));
                    let from = c.st.tool;
                    Some(Phase::Lift(Line::new(from, Pose { p: v3::add(from.p, [0.0, 0.0, LIFT]), q: from.q }, 0.25)))
                } else {
                    None
                }
            }
            (Phase::Near(l), _) => {
                let (to, v) = l.tick();
                c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
                l.over(0.05).then_some(Phase::Tap { t: 0.0, sum: [0.0; 2] })
            }
            (Phase::Tap { t, sum }, Some(g)) => {
                c.task(Pose::IDENTITY, Pose::IDENTITY, g.tool, [0.0, 0.0, TAP_PACE, 0.0, 0.0, 0.0], CARRY, Some(TAP), self.posture);
                let top = (g.tool * g.tip).p[2] + c.m.parts[self.part].height;
                if c.st.w_ext_c[2] > 0.6 * TAP {
                    *t += DT_CTRL;
                    if *t > 0.05 {
                        *sum = add(*sum, scale(centre_of_pressure(&c.st.w_ext_c), DT_CTRL));
                    }
                } else if c.st.tool.p[2] < top + FINGER[0] - 1.6 * NEAR {
                    return c.fail(Reason::Lost, "nothing at the height of its top");
                }
                (*t > 0.15).then(|| {
                    // what was touched is part of its top, so the part stands within a radius of it
                    let shift = scale(*sum, 1.0 / (*t - 0.05));
                    for g in self.others.iter_mut().chain(&mut self.choice) {
                        g.tool.p = v3::add(g.tool.p, [shift[0], shift[1], 0.0]);
                    }
                    self.beside = norm(shift);
                    self.tapped = true;
                    let from = c.st.tool;
                    Phase::Back(Line::new(from, Pose { p: v3::add(from.p, [0.0, 0.0, CLEAR]), q: from.q }, 0.15))
                })
            }
            (Phase::Back(l), Some(g)) => {
                let (to, v) = l.tick();
                c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
                let up = l.over(0.0);
                if up {
                    *c.grip = [OPEN, GRIP_FORCE];
                }
                if l.over(2.0) {
                    return c.fail(Reason::EmptyGrasp, "the fingers do not open");
                }
                (up && c.s.grip_open > OPEN - 5e-3).then(|| {
                    c.why(format!("touched {:.1} mm beside the estimate", 1e3 * self.beside));
                    Phase::Down(Line::new(c.st.tool, g.tool, 0.25))
                })
            }
            (Phase::Lift(l), _) => {
                let (to, v) = l.tick();
                c.task(Pose::IDENTITY, Pose::IDENTITY, to, v, CARRY, None, self.posture);
                l.over(0.1).then(|| {
                    c.why(format!("{:.0} mm up", 1e3 * LIFT));
                    Phase::Weigh { t: 0.0, sum: 0.0 }
                })
            }
            (Phase::Weigh { t, sum }, Some(g)) => {
                *t += DT_CTRL;
                *sum -= c.st.w_ext_c[2] * DT_CTRL;
                let weight = *sum / *t;
                let over = *t > 0.1;
                let part = &c.m.parts[self.part];
                let up = Pose { p: v3::add(g.tool.p, [0.0, 0.0, LIFT]), q: g.tool.q };
                self.still(c, up);
                if over {
                    if (c.s.grip_open - g.opening).abs() > WIDTH_TOL {
                        *c.grip = [OPEN, GRIP_FORCE];
                        return c.fail(Reason::EmptyGrasp, wide(c.s.grip_open, g.opening));
                    }
                    let want = 9.81 * part.mass;
                    if (weight - want).abs() > (0.3 * want).max(0.15) {
                        let reason = if weight < 0.5 * want { Reason::EmptyGrasp } else { Reason::Slipped };
                        return c.fail(reason, format!("weighs {weight:.2} N, the part {want:.2} N"));
                    }
                    c.why(format!("weighs {weight:.2} N"));
                    if let Some(h) = self.got {
                        c.arm.set_payload(Some(carried(part.mass, part.com, part.inertia, &h.tip)));
                    }
                    c.w.held = self.got;
                    return Step::Done;
                }
                None
            }
            _ => return Step::Fail(Reason::Lost),
        };
        if let Some(p) = next {
            self.phase = p;
        }
        Step::Go
    }

    fn phase(&self) -> (usize, &'static str) {
        match self.phase {
            Phase::Look(_) => (0, "look"),
            Phase::Go(_) => (1, "hover"),
            Phase::Down(_) => (2, "descend"),
            Phase::Close { .. } => (3, "close"),
            Phase::Near(_) | Phase::Tap { .. } | Phase::Back(_) => (6, "tap"),
            Phase::Lift(_) => (4, "lift"),
            Phase::Weigh { .. } => (5, "weigh"),
        }
    }
}

fn carried(mass: f64, com: [f64; 3], i: [f64; 6], tip: &Pose) -> Payload {
    let m = [[i[0], i[3], i[4]], [i[3], i[1], i[5]], [i[4], i[5], i[2]]];
    let r = tip.matrix();
    let at = |a: usize, b: usize| (0..3).map(|j| (0..3).map(|k| r[a][j] * m[j][k] * r[b][k]).sum::<f64>()).sum();
    Payload { mass, com: tip.apply(com), inertia: [at(0, 0), at(1, 1), at(2, 2), at(0, 1), at(0, 2), at(1, 2)] }
}
