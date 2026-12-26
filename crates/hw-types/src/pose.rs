use crate::{fm, v3};
use serde::{Deserialize, Serialize};

/// Position in metres and unit quaternion (w, x, y, z). `a * b` is b seen from the parent of a.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "[f64; 7]", into = "[f64; 7]")]
pub struct Pose {
    pub p: [f64; 3],
    pub q: [f64; 4],
}

impl Default for Pose {
    fn default() -> Self {
        Pose::IDENTITY
    }
}

impl From<[f64; 7]> for Pose {
    fn from(a: [f64; 7]) -> Self {
        Pose::new([a[0], a[1], a[2]], [a[3], a[4], a[5], a[6]])
    }
}

impl From<Pose> for [f64; 7] {
    fn from(a: Pose) -> Self {
        a.to_array()
    }
}

impl std::ops::Mul for Pose {
    type Output = Pose;
    fn mul(self, b: Pose) -> Pose {
        Pose::new(self.apply(b.p), qmul(self.q, b.q))
    }
}

pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let t = v3::scale(v3::cross(u, v), 2.0);
    v3::add(v3::add(v, v3::scale(t, q[0])), v3::cross(u, t))
}

pub fn qexp(r: [f64; 3]) -> [f64; 4] {
    let a = v3::norm(r);
    let k = if a < 1e-6 { 0.5 - a * a / 48.0 } else { fm::sin(0.5 * a) / a };
    [fm::cos(0.5 * a), k * r[0], k * r[1], k * r[2]]
}

pub fn qlog(q: [f64; 4]) -> [f64; 3] {
    let q = if q[0] < 0.0 { [-q[0], -q[1], -q[2], -q[3]] } else { q };
    let u = [q[1], q[2], q[3]];
    let s = v3::norm(u);
    let k = if s < 1e-9 { 2.0 } else { 2.0 * fm::atan2(s, q[0]) / s };
    v3::scale(u, k)
}

impl Pose {
    pub const IDENTITY: Pose = Pose { p: [0.0; 3], q: [1.0, 0.0, 0.0, 0.0] };

    pub fn new(p: [f64; 3], q: [f64; 4]) -> Pose {
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if n > 0.0 {
            Pose { p, q: q.map(|x| x / n) }
        } else {
            Pose { p, ..Pose::IDENTITY }
        }
    }

    pub fn from_rotvec(p: [f64; 3], r: [f64; 3]) -> Pose {
        Pose::new(p, qexp(r))
    }

    pub fn from_axis_angle(p: [f64; 3], axis: [f64; 3], angle: f64) -> Pose {
        Pose::from_rotvec(p, v3::scale(v3::unit(axis), angle))
    }

    pub fn from_matrix(p: [f64; 3], m: [[f64; 3]; 3]) -> Pose {
        let t = m[0][0] + m[1][1] + m[2][2];
        let q = if t > 0.0 {
            let s = 2.0 * (t + 1.0).sqrt();
            [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
        } else {
            let i = if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
                0
            } else if m[1][1] >= m[2][2] {
                1
            } else {
                2
            };
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let s = 2.0 * (1.0 + m[i][i] - m[j][j] - m[k][k]).max(0.0).sqrt();
            let mut q = [(m[k][j] - m[j][k]) / s, 0.0, 0.0, 0.0];
            q[1 + i] = 0.25 * s;
            q[1 + j] = (m[j][i] + m[i][j]) / s;
            q[1 + k] = (m[k][i] + m[i][k]) / s;
            q
        };
        Pose::new(p, q)
    }

    pub fn to_array(self) -> [f64; 7] {
        let (p, q) = (self.p, self.q);
        [p[0], p[1], p[2], q[0], q[1], q[2], q[3]]
    }

    pub fn inv(&self) -> Pose {
        let q = [self.q[0], -self.q[1], -self.q[2], -self.q[3]];
        Pose { p: qrot(q, v3::scale(self.p, -1.0)), q }
    }

    pub fn rotate(&self, v: [f64; 3]) -> [f64; 3] {
        qrot(self.q, v)
    }

    pub fn rotate_inv(&self, v: [f64; 3]) -> [f64; 3] {
        qrot([self.q[0], -self.q[1], -self.q[2], -self.q[3]], v)
    }

    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        v3::add(self.p, self.rotate(v))
    }

    pub fn matrix(&self) -> [[f64; 3]; 3] {
        let [w, x, y, z] = self.q;
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    }

    pub fn axis(&self, i: usize) -> [f64; 3] {
        let mut e = [0.0; 3];
        e[i] = 1.0;
        self.rotate(e)
    }

    pub fn rotvec(&self) -> [f64; 3] {
        qlog(self.q)
    }

    /// `log(R_goal R^T)` in the parent frame.
    pub fn rot_error(&self, goal: &Pose) -> [f64; 3] {
        qlog(qmul(goal.q, [self.q[0], -self.q[1], -self.q[2], -self.q[3]]))
    }

    pub fn lerp(&self, goal: &Pose, s: f64) -> Pose {
        let p = v3::add(self.p, v3::scale(v3::sub(goal.p, self.p), s));
        Pose::new(p, qmul(qexp(v3::scale(self.rot_error(goal), s)), self.q))
    }

    /// Wrench given in this frame about its origin, seen from the parent about the parent's origin.
    pub fn wrench(&self, w: [f64; 6]) -> [f64; 6] {
        let f = self.rotate([w[0], w[1], w[2]]);
        let m = v3::add(self.rotate([w[3], w[4], w[5]]), v3::cross(self.p, f));
        [f[0], f[1], f[2], m[0], m[1], m[2]]
    }
}
