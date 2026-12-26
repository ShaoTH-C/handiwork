use crate::filter::LowPass;
use crate::law::Law;
use crate::model::{mat3, M6, V3, V6};
use hw_types::{qexp, qmul, v3, ArmState, Pose, TaskSetpoint, DT_CTRL};

const CUTOFF: f64 = 40.0;
/// of the speed of the tool, the damping takes no more in one period; at 2 it swings itself up
const MOST: f64 = 1.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct Tool {
    /// T in the base: between the fingers, z out of the hand, y the way they close
    pub pose: Pose,
    /// of T, axes of the base; None = made from the poses
    pub twist: Option<[f64; 6]>,
    /// surroundings on the tool about T, axes of T, without weight
    pub wrench: [f64; 6],
}

fn split(a: &[f64; 6]) -> ([f64; 3], [f64; 3]) {
    ([a[0], a[1], a[2]], [a[3], a[4], a[5]])
}

fn joined(a: [f64; 3], b: [f64; 3]) -> [f64; 6] {
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

fn turned(p: &Pose, a: &[f64; 6]) -> [f64; 6] {
    let (v, w) = split(a);
    joined(p.rotate(v), p.rotate(w))
}

pub(crate) fn carried(a: &[f64; 6], r: [f64; 3]) -> [f64; 6] {
    let (v, w) = split(a);
    joined(v3::add(v, v3::cross(w, r)), w)
}

fn seen(t: &TaskSetpoint, tool: &Pose, twist: &[f64; 6], late: &Pose, wrench: &[f64; 6]) -> ArmState {
    let to_c = t.frame.inv();
    let tip = to_c * *late * t.tip;
    ArmState {
        tool: *tool,
        tip_in_c: to_c * *tool * t.tip,
        tip_in_c_f: tip,
        tip_twist_c: turned(&to_c, &carried(twist, tool.rotate(t.tip.p))),
        w_ext_c: turned(&tip, &t.tip.inv().wrench(*wrench)),
        sigma_min: 1.0,
        ..ArmState::default()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Rate {
    dt: f64,
    last: Option<Pose>,
}

impl Rate {
    pub fn new(dt: f64) -> Rate {
        Rate { dt, last: None }
    }

    /// `None` for the first pose.
    pub fn step(&mut self, p: &Pose) -> Option<[f64; 6]> {
        let last = self.last.replace(*p)?;
        Some(joined(v3::sub(p.p, last.p), last.rot_error(p)).map(|x| x / self.dt))
    }
}

/// For a tool too light for this damping other masses, what it weighs along an axis while the rest gives way, and less stiffness.
fn eased(t: &TaskSetpoint, heavy: &M6, mass: &[f64; 6], law: &Law) -> Option<([f64; 6], [f64; 6])> {
    let damping = |m: &[f64; 6], k: &[f64; 6]| -> [f64; 6] {
        std::array::from_fn(|i| if t.force_axis[i] { law.damping[i] } else { 2.0 * t.zeta[i] * (k[i] * m[i]).sqrt() })
    };
    let calm = |d: [f64; 6]| (heavy * (MOST / law.dt) - M6::from_diagonal(&V6::from(d))).cholesky().is_some();
    let mut k = t.stiffness;
    if calm(damping(mass, &k)) {
        return None;
    }
    let free = heavy.try_inverse()?;
    let mass = std::array::from_fn(|i| 1.0 / free[(i, i)]);
    for _ in 0..300 {
        let d = damping(&mass, &k);
        if calm(d) {
            break;
        }
        let taken = |i: usize| if t.force_axis[i] { 0.0 } else { d[i] * free[(i, i)] };
        let most = (0..6).max_by(|&a, &b| taken(a).total_cmp(&taken(b)))?;
        k[most] *= 0.95;
    }
    Some((mass, k))
}

/// For an arm that takes torques: springs along the axes of the task, a contact force on those that press.
#[derive(Clone, Debug)]
pub struct Impedance {
    law: Law,
    rate: Rate,
    smooth: LowPass<6>,
    force: LowPass<6>,
    late: LowPass<7>,
    soft: Option<(usize, f64)>,
}

impl Impedance {
    pub fn new(period: f64) -> Impedance {
        Impedance {
            law: Law::new(period),
            rate: Rate::new(period),
            smooth: LowPass::new(CUTOFF, period),
            force: LowPass::new(CUTOFF, period),
            late: LowPass::new(CUTOFF, period),
            soft: None,
        }
    }

    /// What the arm has to make at T, axes of the base: `J^T` times this plus gravity and Coriolis torques.
    /// `inertia` is `(J M^-1 J^T)^-1`.
    pub fn wrench(&mut self, tool: &Tool, t: &TaskSetpoint, inertia: &[[f64; 6]; 6]) -> [f64; 6] {
        let slow = self.smooth.step(&self.rate.step(&tool.pose).unwrap_or_default());
        let twist = tool.twist.unwrap_or(slow);
        let now = seen(t, &tool.pose, &twist, &self.late.pose(&tool.pose), &self.force.step(&tool.wrench));
        let r = tool.pose.rotate(t.tip.p);
        let mut back = M6::identity();
        back.fixed_view_mut::<3, 3>(0, 3).copy_from(&V3::from(r).cross_matrix());
        let at_tip = back.transpose() * M6::from_fn(|i, j| inertia[i][j]) * back;
        let c = mat3(&t.frame);
        let mass = std::array::from_fn(|i| {
            let axis: V3 = c.column(i % 3).into_owned();
            let b = 3 * (i / 3);
            axis.dot(&(at_tip.fixed_view::<3, 3>(b, b) * axis))
        });
        let mut axes = M6::zeros();
        axes.fixed_view_mut::<3, 3>(0, 0).copy_from(&c);
        axes.fixed_view_mut::<3, 3>(3, 3).copy_from(&c);
        let (mass, stiffness) = eased(t, &(axes.transpose() * at_tip * axes), &mass, &self.law).unwrap_or((mass, t.stiffness));
        let less = |i: &usize| stiffness[*i] / t.stiffness[*i];
        let softest = (0..6).filter(|i| less(i) < 1.0).min_by(|a, b| less(a).total_cmp(&less(b)));
        self.soft = softest.map(|i| (i, stiffness[i]));
        let e = self.law.step(&TaskSetpoint { stiffness, ..*t }, &now, &mass);
        let lead: V6 = turned(&t.frame, &e.lead).into();
        let f = V6::from(turned(&t.frame, &e.force)) + at_tip * lead;
        let (force, torque) = split(&f.into());
        joined(force, v3::add(torque, v3::cross(r, force)))
    }

    /// Axis of the frame, 0 to 5, and the stiffness it had in the last call, if the tool is too light there for more.
    pub fn softened(&self) -> Option<(usize, f64)> {
        self.soft
    }
}

/// N s/m for every second of the period: an arm that answers this late hops on a hard face without it
const CALM: f64 = 3e5;

/// For an arm that only takes poses: the same law moves a mass that is not there, and the arm goes where it went.
#[derive(Clone, Debug)]
pub struct Admittance {
    law: Law,
    ticks: usize,
    mass: [f64; 6],
    /// N s/m along the axis that presses, while the face pushes back
    pub damping: f64,
    at: Option<Pose>,
    twist: [f64; 6],
}

impl Admittance {
    /// kg and kg m^2 at the tip. Heavier gives way more slowly, lighter rattles on a hard face when the arm lags behind.
    pub fn new(period: f64, mass: f64, inertia: f64) -> Admittance {
        let ticks = ((period / DT_CTRL).round() as usize).max(1);
        let (mass, damping) = (joined([mass; 3], [inertia; 3]), if period > 2e-3 { CALM * period } else { 0.0 });
        Admittance { law: Law::new(period / ticks as f64), ticks, mass, damping, at: None, twist: [0.0; 6] }
    }

    pub fn reset(&mut self) {
        self.law.reset();
        self.at = None;
    }

    /// Where T has to be at the end of this period, in the base.
    pub fn pose(&mut self, tool: &Tool, t: &TaskSetpoint) -> Pose {
        if self.at.is_none() {
            self.twist = [0.0; 6];
        }
        let mut at = self.at.unwrap_or(tool.pose);
        let dt = self.law.dt;
        for _ in 0..self.ticks {
            let now = seen(t, &at, &self.twist, &tool.pose, &tool.wrench);
            let e = self.law.step(t, &now, &self.mass);
            let v: [f64; 6] = std::array::from_fn(|i| {
                let (m, f) = (self.mass[i], now.w_ext_c[i]);
                let firm = if i < 3 && t.force_axis[i] { (f.abs() / (0.5 * t.wrench_ref[i].abs()).max(1.0)).min(1.0) } else { 0.0 };
                (now.tip_twist_c[i] + ((e.force[i] + f) / m + e.lead[i]) * dt) / (1.0 + firm * self.damping * dt / m)
            });
            let v = turned(&t.frame, &v);
            let (p, w) = split(&v);
            let tip = at * t.tip;
            let tip = Pose::new(v3::add(tip.p, v3::scale(p, dt)), qmul(qexp(v3::scale(w, dt)), tip.q));
            at = tip * t.tip.inv();
            self.twist = carried(&v, v3::sub(at.p, tip.p));
        }
        self.at = Some(at);
        at
    }

    pub fn twist(&self) -> [f64; 6] {
        self.twist
    }
}
