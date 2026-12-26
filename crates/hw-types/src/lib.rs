//! Types shared by the handiwork crates. SI units, twists and wrenches linear part first.

pub mod fm;
mod pose;
mod rng;
pub mod v3;

pub use pose::{qexp, qlog, qmul, qrot, Pose};
pub use rng::Pcg32;

use serde::{Deserialize, Serialize};

pub const N: usize = 7;
/// t, q[7], qd[7], grip_open, ft_raw[6]
pub const SENSE_LEN: usize = 22;
/// tau[7], grip_open, grip_force, look
pub const CMD_LEN: usize = 10;
pub const TEL_LEN: usize = 96;
pub const DT_CTRL: f64 = 1e-3;
pub const DT_PHYS: f64 = 5e-4;
pub const TAU_MAX: [f64; N] = [87., 87., 87., 87., 12., 12., 12.];

#[derive(Clone, Copy, Debug, Default)]
pub struct Sense {
    pub t: f64,
    pub q: [f64; N],
    pub qd: [f64; N],
    pub grip_open: f64,
    pub ft_raw: [f64; 6],
}

impl Sense {
    pub fn from_array(a: &[f64; SENSE_LEN]) -> Sense {
        Sense {
            t: a[0],
            q: std::array::from_fn(|i| a[1 + i]),
            qd: std::array::from_fn(|i| a[8 + i]),
            grip_open: a[15],
            ft_raw: std::array::from_fn(|i| a[16 + i]),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Command {
    pub tau: [f64; N],
    pub grip_open: f64,
    pub grip_force: f64,
    pub look: bool,
}

impl Command {
    pub fn to_array(&self) -> [f64; CMD_LEN] {
        let mut a = [0.0; CMD_LEN];
        a[..N].copy_from_slice(&self.tau);
        a[7] = self.grip_open;
        a[8] = self.grip_force;
        a[9] = f64::from(self.look);
        a
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Setpoint {
    Hold,
    Joint { q: [f64; N], qd: [f64; N], qdd: [f64; N] },
    Task(TaskSetpoint),
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TaskSetpoint {
    /// C in W
    pub frame: Pose,
    /// tip of the held part in T
    pub tip: Pose,
    pub pose_ref: Pose,
    /// rate of `pose_ref`; on a force axis the speed limit of the approach, 0 = 30 mm/s and 0.5 rad/s
    pub twist_ref: [f64; 6],
    pub force_axis: [bool; 6],
    pub stiffness: [f64; 6],
    pub zeta: [f64; 6],
    pub wrench_ref: [f64; 6],
    pub posture: [f64; N],
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ArmState {
    /// T in W
    pub tool: Pose,
    pub tip_in_c: Pose,
    /// `tip_in_c` behind the same filter as `w_ext_c`
    pub tip_in_c_f: Pose,
    pub tip_twist_c: [f64; 6],
    /// environment on tool, about the tip, axes of C
    pub w_ext_c: [f64; 6],
    pub residual: [f64; N],
    pub pushed: bool,
    pub sigma_min: f64,
    pub saturated: bool,
}

/// Held part in T, inertia about its centre of mass: xx yy zz xy xz yz.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Payload {
    pub mass: f64,
    pub com: [f64; 3],
    pub inertia: [f64; 6],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < tol, "{a:?} {b:?}");
        }
    }

    fn random_pose(g: &mut Pcg32) -> Pose {
        Pose::new(std::array::from_fn(|_| g.uniform(-1.0, 1.0)), std::array::from_fn(|_| g.normal()))
    }

    #[test]
    fn pose_algebra() {
        let mut g = Pcg32::new(3);
        for _ in 0..200 {
            let (a, b) = (random_pose(&mut g), random_pose(&mut g));
            close(&(a * a.inv()).to_array(), &Pose::IDENTITY.to_array(), 1e-14);
            let v = [0.3, -0.2, 0.7];
            close(&(a * b).apply(v), &a.apply(b.apply(v)), 1e-14);
            close(&qexp(a.rotvec()).map(|x| x * a.q[0].signum()), &a.q, 1e-14);
            let m = a.matrix();
            close(&a.rotate(v), &std::array::from_fn::<f64, 3, _>(|i| v3::dot(m[i], v)), 1e-14);
            let c = Pose::from_matrix(a.p, m);
            close(&c.q.map(|x| x * c.q[0].signum() * a.q[0].signum()), &a.q, 1e-13);
            close(&a.lerp(&b, 1.0).inv().rot_error(&b.inv()), &[0.0; 3], 1e-7);
            close(&a.lerp(&b, 0.5).rot_error(&b), &a.rot_error(&b).map(|x| x * 0.5), 1e-12);
        }
    }

    #[test]
    fn wrench_keeps_power() {
        let mut g = Pcg32::new(4);
        let a = random_pose(&mut g);
        let w: [f64; 6] = std::array::from_fn(|_| g.normal());
        let (v, om) = ([0.1, 0.2, -0.3], [0.5, -0.4, 0.9]);
        let va = v3::add(v, v3::cross(om, a.p));
        let local = v3::dot([w[0], w[1], w[2]], a.rotate_inv(va)) + v3::dot([w[3], w[4], w[5]], a.rotate_inv(om));
        let p = a.wrench(w);
        let parent = v3::dot([p[0], p[1], p[2]], v) + v3::dot([p[3], p[4], p[5]], om);
        assert!((local - parent).abs() < 1e-14);
    }

    #[test]
    fn random_moments() {
        let mut g = Pcg32::new(1);
        let n = 20000;
        let (mut s, mut s2, mut u) = (0.0, 0.0, 0.0);
        for _ in 0..n {
            let x = g.normal();
            s += x;
            s2 += x * x;
            u += g.uniform(2.0, 4.0);
        }
        let n = f64::from(n);
        assert!((s / n).abs() < 0.03 && (s2 / n - 1.0).abs() < 0.04 && (u / n - 3.0).abs() < 0.02);
    }

    #[test]
    fn pose_is_seven_numbers_in_json() {
        let p: Pose = serde_json::from_str("[1, 2, 3, 0, 0, 0, 2]").unwrap();
        assert_eq!(p.q, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(serde_json::to_string(&p).unwrap(), "[1.0,2.0,3.0,0.0,0.0,0.0,1.0]");
        let s: Setpoint = serde_json::from_str(r#""hold""#).unwrap();
        assert!(matches!(s, Setpoint::Hold));
    }
}
