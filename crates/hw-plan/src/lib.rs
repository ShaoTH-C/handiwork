//! Tool paths over the bench: lift, transfer, descend, checked against boxes and timed at the joint limits.

mod collide;
mod posture;
mod spline;
mod toppra;
mod way;

pub use collide::{clearance, segment_box};
pub use toppra::toppra;

use hw_arm::Arm;
use hw_types::{v3, Pose, Setpoint, DT_CTRL};
use posture::{candidates, far};
use spline::Spline;
use std::cell::Cell;
use std::fmt;
use toppra::{Profile, GRID};
use way::{length, poses};

#[derive(Clone, Copy, Debug)]
pub struct Box3 {
    pub pose: Pose,
    pub half: [f64; 3],
}

#[derive(Clone, Debug, Default)]
pub struct JointTraj {
    pub dt: f64,
    pub q: Vec<[f64; 7]>,
    pub qd: Vec<[f64; 7]>,
    pub qdd: Vec<[f64; 7]>,
}

impl JointTraj {
    pub fn duration(&self) -> f64 {
        self.dt * self.q.len().saturating_sub(1) as f64
    }

    pub fn setpoint(&self, i: usize) -> Setpoint {
        match (self.q.get(i), self.q.last()) {
            (Some(&q), _) => Setpoint::Joint { q, qd: self.qd[i], qdd: self.qdd[i] },
            (None, Some(&q)) => Setpoint::Joint { q, qd: [0.0; 7], qdd: [0.0; 7] },
            _ => Setpoint::Hold,
        }
    }

    /// Steps of the acceleration become ramps, both ends stay at rest.
    fn smooth(&self, n: usize) -> JointTraj {
        let (last, zero) = (self.q.len() - 1, [0.0; 7]);
        let mean = |x: &[[f64; 7]], before: [f64; 7], after: [f64; 7]| {
            let get = |i: isize| match usize::try_from(i) {
                Err(_) => before,
                Ok(i) => x.get(i).copied().unwrap_or(after),
            };
            let mut sum = before.map(|v| v * n as f64);
            (0..(last + n) as isize)
                .map(|i| {
                    let (new, old) = (get(i), get(i - n as isize));
                    sum = std::array::from_fn(|k| sum[k] + new[k] - old[k]);
                    sum.map(|v| v / n as f64)
                })
                .collect::<Vec<_>>()
        };
        JointTraj {
            dt: self.dt,
            q: mean(&self.q, self.q[0], self.q[last]),
            qd: mean(&self.qd, zero, zero),
            qdd: mean(&self.qdd, zero, zero),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanError {
    Unreachable,
    Collision,
    Timing,
    /// this many times slower than through a few of the waypoints
    Slow(f64),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            PlanError::Unreachable => "goal out of reach",
            PlanError::Collision => "no free path",
            PlanError::Timing => "path cannot be timed",
            PlanError::Slow(k) => {
                return write!(
                    f,
                    "the waypoints zigzag, through a few of them the move is {k:.1} times faster: leave some out or smooth them"
                )
            }
        })
    }
}

impl std::error::Error for PlanError {}

const PLANE: f64 = 0.25;
const NEAR: f64 = 0.02;
/// a straight tool path that takes longer is compared with a swing in joint space
const PATIENCE: f64 = 2.5;
const PLANES: usize = 4;
const ENDS: usize = 24;
const TRIES: usize = 5;
/// the hand 0.7 m up, from there every posture is reached without a dip
const OVER: [f64; 7] = [0.0, -0.9, 0.0, -2.0, 0.0, 1.571, 0.785];
const APART: f64 = 0.25;
const JUMP: f64 = 0.35;
const DIP: f64 = 0.03;
const ROUND: usize = 6;
const SPACING: f64 = 0.005;
const MARGIN: f64 = 0.02;
const LIMIT_SCALE: f64 = 0.6;
const SMOOTH: usize = 40;

/// `w_exp` is the wrench on the tool in W that the job will bring.
pub fn best_posture(arm: &Arm, goal: &Pose, w_exp: &[f64; 6], obstacles: &[Box3]) -> Result<[f64; 7], PlanError> {
    candidates(arm, goal, w_exp, obstacles).first().map(|c| c.1).ok_or(PlanError::Unreachable)
}

/// Up, across, down, and ends in a good posture for `w_exp`.
pub fn plan_move(arm: &Arm, q0: &[f64; 7], goal: &Pose, w_exp: &[f64; 6], obstacles: &[Box3]) -> Result<JointTraj, PlanError> {
    // a joint may rest against its stop
    let q0 = &std::array::from_fn(|i| q0[i].clamp(arm.model.q_min[i] + 1e-3, arm.model.q_max[i] - 1e-3));
    let mut all = candidates(arm, goal, w_exp, obstacles);
    if all.is_empty() {
        let mut reach = false;
        arm.model.sweep(goal, 0.05, |_| reach = true);
        return Err(if reach { PlanError::Collision } else { PlanError::Unreachable });
    }
    for e in &mut all {
        e.0 += 0.3 * far(&e.1, q0);
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // only postures the arm can leave again straight up
    let mut ends: Vec<Vec<[f64; 7]>> = vec![];
    for (_, q) in &all {
        if ends.len() < ENDS && ends.iter().all(|e| far(&e[0], q) > APART) {
            ends.extend(raise(arm, q));
        }
    }

    let start = arm.fk(q0);
    let begin = raise(arm, q0);
    let (vmax, amax) = (arm.model.qd_max.map(|v| v * LIMIT_SCALE), arm.model.qdd_max.map(|a| a * LIMIT_SCALE));
    let error = Cell::new(PlanError::Unreachable);
    let clear = |path: Option<Vec<[f64; 7]>>| {
        let path = path?;
        if free(arm, &path, obstacles) {
            return Some(path);
        }
        error.set(PlanError::Collision);
        None
    };
    let timed =
        |path: &Vec<[f64; 7]>| Profile::new(path, &vmax, &amax, GRID).and_then(|p| p.sampled(&vmax, &amax)).map_err(|e| error.set(e)).ok();
    let near = (start.p[0] - goal.p[0]).abs().max((start.p[1] - goal.p[1]).abs()) < NEAR;
    let direct = near.then_some(None);
    for plane in direct.into_iter().chain((0..PLANES).map(|i| Some(PLANE + 0.05 * i as f64))) {
        let way = poses(&start, goal, plane);
        // the smoothest way and by far the dearest to find
        let dear = if plane.is_none_or(|z| z == PLANE) { 2 } else { 0 };
        let mut best = ends.iter().take(dear).filter_map(|e| clear(follow(arm, q0, &e[0], &way))).find_map(|p| timed(&p));
        if best.as_ref().is_none_or(|t| t.duration() > PATIENCE) {
            let mut more: Vec<_> = ends.iter().take(TRIES).filter_map(|e| clear(glide(arm, q0, &e[0], &way))).collect();
            if let (Some(z), Some(up)) = (plane, &begin) {
                more.extend(ends.iter().filter_map(|e| clear(swing(arm, up, e, z, None))));
                if best.is_none() && more.is_empty() {
                    more.extend(ends.iter().filter_map(|e| clear(swing(arm, up, e, z, Some(&OVER)))));
                }
            }
            let mut more: Vec<_> = more.into_iter().map(|p| (rush(&p, &vmax), p)).collect();
            more.sort_by(|a, b| a.0.total_cmp(&b.0));
            let short = more.iter().filter_map(|(_, p)| timed(p)).take(2);
            best = best.into_iter().chain(short).min_by(|a, b| a.duration().total_cmp(&b.duration()));
        }
        if let Some(t) = best {
            return Ok(t.smooth(SMOOTH));
        }
    }
    Err(error.get())
}

fn rush(path: &[[f64; 7]], vmax: &[f64; 7]) -> f64 {
    let step = |w: &[[f64; 7]]| (0..7).map(|k| (w[1][k] - w[0][k]).abs() / vmax[k]).fold(0.0, f64::max);
    path.windows(2).map(step).sum()
}

fn between(a: &[f64; 7], b: &[f64; 7], s: f64) -> [f64; 7] {
    std::array::from_fn(|k| a[k] + s * (b[k] - a[k]))
}

fn turn(arm: &Arm, q0: &[f64; 7], to: f64, way: &[Pose]) -> Option<Vec<[f64; 7]>> {
    let mut path = vec![*q0];
    for (i, p) in way.iter().enumerate() {
        let last = path[i];
        let mut next: Option<(f64, [f64; 7])> = None;
        arm.model.branches(p, q0[6] + ease(i, way.len()) * (to - q0[6]), |q| {
            let d = far(&q, &last);
            if d < next.map_or(JUMP, |n| n.0) {
                next = Some((d, q));
            }
        });
        path.push(next?.1);
    }
    Some(path)
}

/// Like `follow` for a twentieth of the work, but only the last joint is told where to go.
fn glide(arm: &Arm, q0: &[f64; 7], end: &[f64; 7], way: &[Pose]) -> Option<Vec<[f64; 7]>> {
    turn(arm, q0, end[6], way).filter(|p| far(&p[p.len() - 1], end) < 0.02)
}

fn raise(arm: &Arm, q: &[f64; 7]) -> Option<Vec<[f64; 7]>> {
    let from = arm.fk(q);
    let top = PLANE + 0.05 * (PLANES - 1) as f64;
    let way = poses(&from, &Pose { p: [from.p[0], from.p[1], top.max(from.p[2])], ..from }, None);
    [q[6], arm.model.home[6]].into_iter().find_map(|to| turn(arm, q, to, &way))
}

/// For postures no tool path connects.
fn swing(arm: &Arm, up: &[[f64; 7]], down: &[[f64; 7]], plane: f64, over: Option<&[f64; 7]>) -> Option<Vec<[f64; 7]>> {
    let cut = |p: &[[f64; 7]]| p.iter().position(|q| arm.fk(q).p[2] > plane - 1e-6).unwrap_or(p.len() - 1) + 1;
    let (up, down) = (&up[..cut(up)], &down[..cut(down)]);
    let mut path = up.to_vec();
    let high = path.len() - 1;
    for to in over.into_iter().chain(down.last()) {
        let from = path[path.len() - 1];
        let n = (far(&from, to) / 0.04).ceil() as usize;
        path.extend((1..=n).map(|i| between(&from, to, i as f64 / n as f64)));
    }
    if path[high..].iter().any(|q| arm.fk(q).p[2] < PLANE - DIP) {
        return None;
    }
    path.extend(down.iter().rev().skip(1));
    let round = |i: usize| {
        let r = i.min(path.len() - 1 - i).min(ROUND);
        let mean = |k: usize| path[i - r..=i + r].iter().map(|q| q[k]).sum::<f64>() / (2 * r + 1) as f64;
        std::array::from_fn(mean)
    };
    Some((0..path.len()).map(round).collect())
}

/// Without collision check; m/s and m/s^2, a radian counts as 0.2 m.
pub fn plan_line(arm: &Arm, q0: &[f64; 7], goal: &Pose, vmax: f64, amax: f64) -> Result<JointTraj, PlanError> {
    let start = arm.fk(q0);
    let len = length(&start, goal);
    let still = JointTraj { dt: DT_CTRL, q: vec![*q0], qd: vec![[0.0; 7]], qdd: vec![[0.0; 7]] };
    if len < 1e-6 {
        return Ok(still);
    }
    let n = (len / SPACING).ceil().max(4.0) as usize;
    let mut q = vec![*q0];
    for i in 1..=n {
        let last = q[i - 1];
        let next = arm.ik(&start.lerp(goal, i as f64 / n as f64), &last, &last).map_err(|_| PlanError::Unreachable)?;
        if far(&next, &last) > 0.3 {
            return Err(PlanError::Unreachable);
        }
        q.push(next);
    }
    let path = Spline::new((0..=n).map(|i| len * i as f64 / n as f64).collect(), q);
    let run = |v: f64, a: f64| {
        let v = v.min((a * len).sqrt());
        let total = len / v + v / a;
        let mut worst = 0f64;
        let mut out = JointTraj { dt: DT_CTRL, ..Default::default() };
        for i in 0..=(total / DT_CTRL).ceil() as usize {
            let t = (i as f64 * DT_CTRL).min(total);
            let (s, ds, dds) = if t < v / a {
                (0.5 * a * t * t, a * t, a)
            } else if t < total - v / a {
                (v * (t - 0.5 * v / a), v, 0.0)
            } else {
                let r = total - t;
                (len - 0.5 * a * r * r, a * r, -a)
            };
            let (q, dq, ddq) = path.at(s);
            out.q.push(q);
            out.qd.push(dq.map(|x| x * ds));
            out.qdd.push(std::array::from_fn(|k| dq[k] * dds + ddq[k] * ds * ds));
            for k in 0..7 {
                worst = worst.max(dq[k].abs() * ds / arm.model.qd_max[k]);
                worst = worst.max((out.qdd[i][k].abs() / arm.model.qdd_max[k]).sqrt());
            }
        }
        (out, worst)
    };
    let (out, worst) = run(vmax, amax);
    let slow = LIMIT_SCALE / worst;
    Ok(if slow < 1.0 { run(vmax * slow, amax * slow * slow).0 } else { out }.smooth(SMOOTH))
}

fn ease(i: usize, n: usize) -> f64 {
    let s = (1.25 * (i as f64 + 1.0) / n as f64).min(1.0);
    s * s * (3.0 - 2.0 * s)
}

fn follow(arm: &Arm, q0: &[f64; 7], end: &[f64; 7], poses: &[Pose]) -> Option<Vec<[f64; 7]>> {
    let mut path = vec![*q0];
    for (i, p) in poses.iter().enumerate() {
        let last = path[path.len() - 1];
        let q = arm.model.track(p, &last, &between(q0, end, ease(i, poses.len())))?;
        if far(&q, &last) > JUMP {
            return None;
        }
        path.push(q);
    }
    (far(&path[path.len() - 1], end) < 0.02).then_some(path)
}

/// Keeps `MARGIN`, or the room there is at the ends while within 60 mm of them.
fn free(arm: &Arm, path: &[[f64; 7]], obstacles: &[Box3]) -> bool {
    let room = |q: &[f64; 7]| clearance(arm, q, obstacles, MARGIN);
    let ends = [0, path.len() - 1].map(|i| (arm.fk(&path[i]).p, room(&path[i]) - 1e-3));
    path.iter().all(|q| {
        let c = room(q);
        c >= MARGIN || ends.iter().any(|(p, r)| c >= *r && v3::norm(v3::sub(arm.fk(q).p, *p)) < 0.06)
    })
}
