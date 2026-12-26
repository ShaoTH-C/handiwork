//! What every skill sees, and the motions they share.

pub mod fit;
pub mod insert;
pub mod mesh;
pub mod pick;
pub mod rest;
pub mod thread;

use crate::contact::{Contact, V2};
use crate::feel::PRESS;
use crate::manifest::{Goal, Manifest, PartKind};
use crate::search::Strategy;
use crate::world::{Held, World};
use fit::{Entry, Seat};
use hw_arm::Arm;
use hw_plan::{plan_move, Box3, JointTraj, PlanError};
use hw_types::{fm, v3, ArmState, Payload, Pose, Sense, Setpoint, TaskSetpoint, DT_CTRL};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Jammed,
    Lost,
    EmptyGrasp,
    Slipped,
    Unreachable,
    NoPath,
    CrossThread,
    Overload,
    Timeout,
    /// the sensor tells what the tool does to the world, not the other way round
    WrenchSign,
    /// the part stands on something and the sensor does not know
    NoForce,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Reason::Jammed => "jammed",
            Reason::Lost => "lost",
            Reason::EmptyGrasp => "empty_grasp",
            Reason::Slipped => "slipped",
            Reason::Unreachable => "unreachable",
            Reason::NoPath => "no_path",
            Reason::CrossThread => "cross_thread",
            Reason::Overload => "overload",
            Reason::Timeout => "timeout",
            Reason::WrenchSign => "wrench_sign",
            Reason::NoForce => "no_force",
        }
    }
}

impl From<PlanError> for Reason {
    fn from(e: PlanError) -> Reason {
        if e == PlanError::Unreachable {
            Reason::Unreachable
        } else {
            Reason::NoPath
        }
    }
}

pub enum Step {
    Go,
    Done,
    Fail(Reason),
}

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub t: f64,
    pub kind: &'static str,
    pub skill: &'static str,
    pub detail: String,
    pub why: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Shown {
    pub contact: Contact,
    pub depth: f64,
    pub jam: f64,
    pub cop: V2,
    pub lean: V2,
    pub path: f64,
    pub tries: u32,
}

pub struct Ctx<'a, R = Arm> {
    pub arm: &'a mut R,
    pub m: &'a Manifest,
    pub w: &'a mut World,
    pub s: &'a Sense,
    pub st: &'a ArmState,
    pub strategy: Strategy,
    pub sp: &'a mut Setpoint,
    /// opening and largest force
    pub grip: &'a mut [f64; 2],
    pub look: &'a mut bool,
    pub shown: &'a mut Shown,
    pub why: &'a mut String,
}

/// What fitting a part asks of a robot besides following the setpoint.
pub trait Rig: Sized {
    /// a motion through free air
    type Way: Send + Sync;
    /// presses so evenly that the tip sticks short of its reference
    const STICKS: bool;

    fn way(c: &Ctx<Self>, frame: &Pose, to: Pose) -> Self::Way;
    /// True on arrival.
    fn go(way: &mut Self::Way, c: &mut Ctx<Self>) -> Result<bool, Reason>;
    /// joints to stay close to from there on
    fn posture(way: &Self::Way, c: &Ctx<Self>) -> [f64; 7];
    /// C for a feature that is believed at `p`
    fn frame(p: &Pose) -> Pose;
    /// yaws of the tip in C to come with, worst first
    fn yaws(c: &Ctx<Self>, goal: &Goal, held: &Held) -> Vec<f64>;
    fn tare(&mut self);
    fn load(&self) -> Option<Payload>;
    fn set_load(&mut self, p: Option<Payload>);
    /// limits of the last joint
    fn wrist(&self) -> [f64; 2];
    /// what is left of a speed when somebody wants it slower, m/s
    fn cap(&self, v: f64) -> f64 {
        v
    }
    /// after this long the fingers will not open any more, s
    fn stuck(&self) -> f64 {
        2.0
    }
}

impl Rig for Arm {
    type Way = Move;
    const STICKS: bool = false;

    fn way(c: &Ctx, _: &Pose, to: Pose) -> Move {
        Move::to(c, to, PRESS)
    }

    fn go(way: &mut Move, c: &mut Ctx) -> Result<bool, Reason> {
        way.tick(c)
    }

    fn posture(way: &Move, c: &Ctx) -> [f64; 7] {
        way.end(c.s.q)
    }

    fn frame(p: &Pose) -> Pose {
        let x = p.axis(0);
        Pose::from_axis_angle(p.p, [0.0, 0.0, 1.0], fm::atan2(x[1], x[0]))
    }

    fn yaws(c: &Ctx, goal: &Goal, held: &Held) -> Vec<f64> {
        let turns = if c.m.parts[goal.part].kind == PartKind::Nut { 24 } else { 16 };
        let boxes = c.boxes().unwrap_or_default();
        pick::at_goal(c, goal, &held.tip, held.opening, turns, &boxes).iter().rev().map(|y| y.1).collect()
    }

    fn tare(&mut self) {
        self.bias_wrench();
    }

    fn load(&self) -> Option<Payload> {
        self.payload()
    }

    fn set_load(&mut self, p: Option<Payload>) {
        self.set_payload(p);
    }

    fn wrist(&self) -> [f64; 2] {
        [self.model.q_min[6], self.model.q_max[6]]
    }
}

pub trait Skill<R: Rig = Arm>: Send + Sync {
    fn tick(&mut self, c: &mut Ctx<R>) -> Step;
    fn phase(&self) -> (usize, &'static str);
    fn entry(&self) -> Option<&Entry<R>> {
        None
    }
    fn seat(&self) -> Option<&Seat> {
        None
    }
}

pub const OPEN: f64 = 0.08;
pub const GRIP_FORCE: f64 = 60.0;

/// N/m, N m/rad
pub const CARRY: [f64; 6] = [2000.0, 2000.0, 2000.0, 120.0, 120.0, 120.0];

pub fn about_z(a: f64) -> Pose {
    Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], a)
}

impl<R> Ctx<'_, R> {
    /// Impedance on all axes, or a press force on z instead.
    pub fn task(&mut self, frame: Pose, tip: Pose, to: Pose, twist: [f64; 6], k: [f64; 6], press: Option<f64>, posture: [f64; 7]) {
        *self.sp = Setpoint::Task(TaskSetpoint {
            frame,
            tip,
            pose_ref: to,
            twist_ref: twist,
            force_axis: [false, false, press.is_some(), false, false, false],
            stiffness: k,
            zeta: [1.0; 6],
            wrench_ref: [0.0, 0.0, press.unwrap_or(0.0), 0.0, 0.0, 0.0],
            posture,
        });
    }

    pub fn why(&mut self, text: impl Into<String>) {
        *self.why = text.into();
    }

    pub fn fail(&mut self, r: Reason, why: impl Into<String>) -> Step {
        self.why(why);
        Step::Fail(r)
    }

    pub fn blind(&self) -> bool {
        self.strategy != Strategy::Belief
    }

    pub fn speed(&self) -> f64 {
        self.s.qd.iter().fold(0.0, |m, v| v.abs().max(m))
    }

    pub fn board(&self) -> Option<Pose> {
        let seen = || self.w.features.iter().zip(&self.m.fixtures).filter(|(o, _)| o.seen).map(|(o, f)| o.pose * f.frame.inv());
        let n = seen().count() as f64;
        let first = seen().next()?;
        let turn = seen().fold([0.0; 3], |a, b| v3::add(a, first.rot_error(&b)));
        let p = seen().fold([0.0; 3], |a, b| v3::add(a, b.p));
        Some(Pose::new(v3::scale(p, 1.0 / n), (Pose::from_rotvec([0.0; 3], v3::scale(turn, 1.0 / n)) * first).q))
    }

    pub fn boxes(&self) -> Option<Vec<Box3>> {
        let board = self.board()?;
        Some(self.m.obstacles.iter().map(|o| Box3 { pose: board * o.pose, half: o.half }).collect())
    }
}

pub struct Move {
    goal: Pose,
    press: f64,
    traj: Option<JointTraj>,
    at: usize,
    brake: [f64; 7],
    wait: f64,
}

/// for things that take a few tenths of a second when nothing is in the way
const PATIENCE: f64 = 2.0;

impl Move {
    pub fn to(c: &Ctx, goal: Pose, press: f64) -> Move {
        Move { goal, press, traj: None, at: 0, brake: c.s.q, wait: 0.0 }
    }

    pub fn tick(&mut self, c: &mut Ctx) -> Result<bool, Reason> {
        let Some(traj) = &self.traj else {
            *c.sp = Setpoint::Joint { q: self.brake, qd: [0.0; 7], qdd: [0.0; 7] };
            self.wait += DT_CTRL;
            let boxes = c.boxes();
            if let Some(boxes) = boxes.filter(|_| c.speed() < 0.05) {
                let w = [0.0, 0.0, self.press, 0.0, 0.0, 0.0];
                self.traj = Some(plan_move(c.arm, &c.s.q, &self.goal, &w, &boxes).map_err(|e| {
                    c.why(e.to_string());
                    Reason::from(e)
                })?);
                self.wait = 0.0;
            } else if self.wait > PATIENCE {
                c.why(if c.board().is_some() { "the arm does not come to rest" } else { "the camera does not see the board" });
                return Err(Reason::NoPath);
            }
            return Ok(false);
        };
        *c.sp = traj.setpoint(self.at);
        self.at += 1;
        let Some(last) = traj.q.last().filter(|_| self.at >= traj.q.len()) else { return Ok(false) };
        let off = last.iter().zip(&c.s.q).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        self.wait += DT_CTRL;
        if self.wait > PATIENCE {
            c.why(format!("held up {off:.2} rad before the end"));
            return Err(Reason::NoPath);
        }
        Ok(off < 5e-3 && c.speed() < 0.02)
    }

    pub fn end(&self, now: [f64; 7]) -> [f64; 7] {
        self.traj.as_ref().and_then(|t| t.q.last().copied()).unwrap_or(now)
    }
}

pub struct Line {
    pub from: Pose,
    pub to: Pose,
    t: f64,
    time: f64,
}

impl Line {
    pub fn new(from: Pose, to: Pose, speed: f64) -> Line {
        let way = v3::norm(v3::sub(to.p, from.p)).max(0.1 * v3::norm(from.rot_error(&to)));
        Line { from, to, t: 0.0, time: (1.875 * way / speed).max(0.1) }
    }

    pub fn lasting(self, time: f64) -> Line {
        Line { time: self.time.max(time), ..self }
    }

    /// Share of the way done, and its rate.
    pub fn done(&self) -> (f64, f64) {
        let x = (self.t / self.time).min(1.0);
        (x * x * x * (10.0 - x * (15.0 - 6.0 * x)), 30.0 * x * x * (1.0 - x) * (1.0 - x) / self.time)
    }

    pub fn tick(&mut self) -> (Pose, [f64; 6]) {
        self.t += DT_CTRL;
        let (s, ds) = self.done();
        let v = v3::scale(v3::sub(self.to.p, self.from.p), ds);
        let w = v3::scale(self.from.rot_error(&self.to), ds);
        (self.from.lerp(&self.to, s), [v[0], v[1], v[2], w[0], w[1], w[2]])
    }

    pub fn over(&self, extra: f64) -> bool {
        self.t >= self.time + extra
    }
}
