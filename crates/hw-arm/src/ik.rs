use crate::model::{Kin, Model, J67, M3, M6, V3, V6, V7};
use hw_types::{fm, Pose};
use std::f64::consts::{PI, TAU};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IkError {
    NotConverged { pos: f64, rot: f64 },
}

impl fmt::Display for IkError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let IkError::NotConverged { pos, rot } = self;
        write!(f, "no joint solution, {:.1} mm and {:.1} deg left", pos * 1e3, rot.to_degrees())
    }
}

impl std::error::Error for IkError {}

const EXACT: f64 = 1e-9;
const TOL_POS: f64 = 1e-4;
const TOL_ROT: f64 = 1.7e-3;

fn rz(q: f64) -> M3 {
    let (s, c) = fm::sin_cos(q);
    M3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
}

fn wrap(a: f64) -> f64 {
    a - TAU * (a / TAU).round()
}

impl Model {
    fn miss(&self, k: &Kin, target: &Pose) -> (V6, V3) {
        let t = self.tool(k);
        let r = t.rot_error(target);
        let e = V6::from_fn(|i, _| if i < 3 { target.p[i] - t.p[i] } else { r[i - 3] });
        (e, t.p.into())
    }

    fn descend(&self, target: &Pose, q: &[f64; 7], posture: &[f64; 7]) -> ([f64; 7], f64, f64) {
        let (mut q, goal) = (V7::from(*q), V7::from(*posture));
        for i in 0..50 {
            let k = self.kin(&q.into());
            let (e, x) = self.miss(&k, target);
            let n = e.norm();
            let j = k.jacobian(&x);
            let a = j * j.transpose() + M6::identity() * (2.5e-3 * n.min(1.0) + 1e-9);
            let Some(a) = a.cholesky() else { break };
            let pull = (goal - q)
                * if i > 40 {
                    0.0
                } else if n < 0.05 {
                    0.5
                } else {
                    0.1
                };
            let null = pull - j.transpose() * a.solve(&(j * pull));
            if n < EXACT && null.amax() < 1e-5 {
                break;
            }
            let mut dq = j.transpose() * a.solve(&e) + null;
            let big = dq.amax();
            if big > 0.4 {
                dq *= 0.4 / big;
            }
            q += dq;
            for i in 0..7 {
                q[i] = q[i].clamp(self.q_min[i], self.q_max[i]);
            }
        }
        let (e, _) = self.miss(&self.kin(&q.into()), target);
        (q.into(), e.fixed_rows::<3>(0).norm(), e.fixed_rows::<3>(3).norm())
    }

    /// Needs the Panda layout: axes 1 to 3 meet in the shoulder, 5 and 6 in the wrist, elbow and flange offset.
    pub fn branches(&self, target: &Pose, q7: f64, mut found: impl FnMut([f64; 7])) {
        let t7 = *target * self.tcp.inv();
        let r7 = crate::model::mat3(&t7);
        let r6 = r7 * rz(-q7) * self.mount(6).0.transpose();
        let wrist = V3::from(t7.p) - r6 * self.mount(6).1;
        let shoulder = self.mount(0).1;
        let (d3, a4) = (-self.mount(2).1.y, self.mount(3).1.x);
        let d5 = self.mount(4).1.y;
        let span = wrist - shoulder;
        let (ha, hb) = (d3 * d5 - a4 * a4, a4 * (d3 + d5));
        let c = (span.norm_squared() - 2.0 * a4 * a4 - d3 * d3 - d5 * d5) / (2.0 * fm::hypot(ha, hb));
        if c.abs() > 1.0 {
            return;
        }
        let v = r6.transpose() * span;
        let (rho, beta) = (fm::hypot(v.x, v.y), fm::atan2(v.x, v.y));
        for q4 in [-1.0, 1.0].map(|s| s * fm::acos(c) - fm::atan2(hb, ha)) {
            let (s4, c4) = fm::sin_cos(q4);
            let (u, w) = (a4 - a4 * c4 - d5 * s4, d3 - a4 * s4 + d5 * c4);
            let (along, det) = (c4 * w - s4 * u, u * c4 + w * s4);
            if along.abs() > rho || det.abs() < 1e-9 {
                continue;
            }
            for q6 in [-1.0, 1.0].map(|s| beta + s * fm::acos(along / rho)) {
                let r5 = r6 * rz(-q6) * self.mount(5).0.transpose();
                let z5 = r5.column(2).into_owned();
                let x3 = (span * c4 - z5 * w) / det;
                let z3 = (span * s4 + z5 * u) / det;
                let r3 = M3::from_columns(&[x3, z3.cross(&x3), z3]);
                let r4 = r3 * self.mount(3).0 * rz(q4);
                let m5 = (r4 * self.mount(4).0).transpose() * r5;
                let q5 = fm::atan2(m5[(1, 0)], m5[(0, 0)]);
                for flip in [1.0, -1.0] {
                    let q2 = flip * fm::acos(z3.z.clamp(-1.0, 1.0));
                    let q1 = if fm::hypot(z3.x, z3.y) < 1e-9 { 0.0 } else { fm::atan2(flip * z3.y, flip * z3.x) };
                    let r2 = rz(q1) * self.mount(1).0 * rz(q2);
                    let m3 = (r2 * self.mount(2).0).transpose() * r3;
                    let q3 = fm::atan2(m3[(1, 0)], m3[(0, 0)]);
                    let mut q = [q1, q2, q3, q4, q5, q6, q7].map(wrap);
                    if q[5] < self.q_min[5] {
                        q[5] += TAU;
                    }
                    if self.within_limits(&q) {
                        found(q);
                    }
                }
            }
        }
    }

    pub fn sweep(&self, target: &Pose, step: f64, mut found: impl FnMut([f64; 7])) {
        let n = ((self.q_max[6] - self.q_min[6]) / step) as usize;
        for i in 0..=n {
            self.branches(target, self.q_min[6] + (i as f64 + 0.5) / (n as f64 + 1.0) * (self.q_max[6] - self.q_min[6]), &mut found);
        }
    }

    pub fn track(&self, target: &Pose, q: &[f64; 7], posture: &[f64; 7]) -> Option<[f64; 7]> {
        let (q, pos, rot) = self.descend(target, q, posture);
        (pos + rot < 10.0 * EXACT).then_some(q)
    }

    /// Downhill from `seed`, as close to `posture` as the pose allows. If that ends in a limit, the branch nearest to `seed`.
    pub fn ik(&self, target: &Pose, seed: &[f64; 7], posture: &[f64; 7]) -> Result<[f64; 7], IkError> {
        let (near, pos, rot) = self.descend(target, seed, posture);
        if pos + rot < 10.0 * EXACT {
            return Ok(near);
        }
        let far = |q: &[f64; 7]| (0..7).map(|i| (q[i] - seed[i]).abs()).fold(0.0, f64::max);
        let mut best: Option<[f64; 7]> = None;
        self.sweep(target, PI / 180.0, |q| {
            if best.as_ref().is_none_or(|b| far(&q) < far(b)) {
                best = Some(q);
            }
        });
        match best {
            Some(q) => Ok(q),
            None if pos < TOL_POS && rot < TOL_ROT => Ok(near),
            None => Err(IkError::NotConverged { pos, rot }),
        }
    }
}

/// Inverse iteration, `v` keeps the vector for the next call.
pub fn sigma_min(j: &J67, v: &mut V6, rounds: usize) -> f64 {
    let a = j * j.transpose() + M6::identity() * 1e-12;
    let Some(a) = a.cholesky() else { return 0.0 };
    let mut s = 0.0;
    for _ in 0..rounds {
        let w = a.solve(v);
        let n = w.norm();
        s = 1.0 / n;
        *v = w / n;
    }
    s.sqrt()
}
