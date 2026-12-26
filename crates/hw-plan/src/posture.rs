use crate::collide::clearance;
use crate::Box3;
use hw_arm::Arm;
use hw_types::Pose;
use std::f64::consts::PI;

const STEP: f64 = 5.0 * PI / 180.0;
const LOAD: f64 = 1.0;
const LIMITS: f64 = 0.3;
const SPACE: f64 = 2e-4;
/// below this the arm is too close to a singularity to push with
const SIGMA_MIN: f64 = 0.05;

pub fn cost(arm: &Arm, q: &[f64; 7], w_exp: &[f64; 6], obstacles: &[Box3]) -> f64 {
    let (j, m) = (arm.jacobian(q), &arm.model);
    let mut h = 0.0;
    for i in 0..7 {
        let tau: f64 = (0..6).map(|r| j[r][i] * w_exp[r]).sum();
        let (load, range) = (tau / m.tau_max[i], m.q_max[i] - m.q_min[i]);
        let mid = (q[i] - 0.5 * (m.q_max[i] + m.q_min[i])) / range;
        h += LOAD * load * load + LIMITS * mid * mid;
    }
    let c = clearance(arm, q, obstacles, 0.3).max(1e-3);
    let s = (SIGMA_MIN - arm.sigma_min(q)).max(0.0) / SIGMA_MIN;
    h + SPACE / (c * c) + 10.0 * s
}

pub fn candidates(arm: &Arm, goal: &Pose, w_exp: &[f64; 6], obstacles: &[Box3]) -> Vec<(f64, [f64; 7])> {
    let mut out = vec![];
    arm.model.sweep(goal, STEP, |q| {
        if clearance(arm, &q, obstacles, 0.01) > 0.0 {
            out.push((cost(arm, &q, w_exp, obstacles), q));
        }
    });
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

pub fn far(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    (0..7).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
}
