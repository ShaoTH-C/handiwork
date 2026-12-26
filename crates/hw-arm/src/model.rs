use hw_types::{fm, Payload, Pose};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use serde::Deserialize;

pub type V3 = Vector3<f64>;
pub type M3 = Matrix3<f64>;
pub type V6 = SVector<f64, 6>;
pub type V7 = SVector<f64, 7>;
pub type M6 = SMatrix<f64, 6, 6>;
pub type M7 = SMatrix<f64, 7, 7>;
pub type J67 = SMatrix<f64, 6, 7>;

pub const GRAVITY: f64 = 9.81;

#[derive(Deserialize)]
struct LinkFile {
    parent_p: [f64; 3],
    parent_q: [f64; 4],
    axis: [f64; 3],
    mass: f64,
    com: [f64; 3],
    inertia: [f64; 6],
    armature: f64,
    damping: f64,
    q_min: f64,
    q_max: f64,
    qd_max: f64,
    qdd_max: f64,
    tau_max: f64,
}

#[derive(Deserialize)]
struct FrameFile {
    p: [f64; 3],
    q: [f64; 4],
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Capsule {
    pub link: usize,
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub r: f64,
}

#[derive(Deserialize)]
struct ArmFile {
    links: Vec<LinkFile>,
    hand: Payload,
    tcp: FrameFile,
    ft: FrameFile,
    #[serde(default)]
    capsules: Vec<Capsule>,
    home: [f64; 7],
}

/// inertia about the centre of mass
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub mass: f64,
    pub com: V3,
    pub inertia: M3,
}

pub fn mat3(p: &Pose) -> M3 {
    let m = p.matrix();
    M3::from_fn(|i, j| m[i][j])
}

impl Body {
    pub fn new(mass: f64, com: [f64; 3], i: [f64; 6]) -> Body {
        Body { mass, com: com.into(), inertia: M3::new(i[0], i[3], i[4], i[3], i[1], i[5], i[4], i[5], i[2]) }
    }

    pub fn moved(&self, x: &Pose) -> Body {
        let r = mat3(x);
        Body { mass: self.mass, com: V3::from(x.p) + r * self.com, inertia: r * self.inertia * r.transpose() }
    }

    pub fn join(&self, b: &Body) -> Body {
        let mass = self.mass + b.mass;
        if mass <= 0.0 {
            return *self;
        }
        let com = (self.com * self.mass + b.com * b.mass) / mass;
        let shift = |x: &Body| {
            let d = x.com - com;
            x.inertia + (M3::identity() * d.dot(&d) - d * d.transpose()) * x.mass
        };
        Body { mass, com, inertia: shift(self) + shift(b) }
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    parent: [(M3, V3); 7],
    axis: [V3; 7],
    pub links: [Body; 7],
    pub hand: Body,
    pub armature: V7,
    pub damping: V7,
    pub q_min: [f64; 7],
    pub q_max: [f64; 7],
    pub qd_max: [f64; 7],
    pub qdd_max: [f64; 7],
    pub tau_max: [f64; 7],
    /// T and S in the link 7 frame
    pub tcp: Pose,
    pub ft: Pose,
    pub capsules: Vec<Capsule>,
    pub home: [f64; 7],
}

#[derive(Clone, Debug)]
pub struct Kin {
    pub r: [M3; 7],
    pub p: [V3; 7],
    pub z: [V3; 7],
}

/// Angular velocity and acceleration, and the acceleration of a point minus gravity, in W.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub w: V3,
    pub dw: V3,
    pub a: V3,
}

fn turn(axis: &V3, q: f64) -> M3 {
    let (s, c) = fm::sin_cos(q);
    let k = axis.cross_matrix();
    M3::identity() + k * s + k * k * (1.0 - c)
}

impl Model {
    pub fn from_json(text: &str) -> Result<Model, String> {
        let f: ArmFile = serde_json::from_str(text).map_err(|e| format!("arm.json: {e}"))?;
        let l: &[LinkFile; 7] = f.links.as_slice().try_into().map_err(|_| format!("arm.json: {} links, expected 7", f.links.len()))?;
        if f.capsules.iter().any(|c| c.link > 6) {
            return Err("arm.json: capsule on a link above 6".into());
        }
        Ok(Model {
            parent: std::array::from_fn(|i| (mat3(&Pose::new(l[i].parent_p, l[i].parent_q)), l[i].parent_p.into())),
            axis: std::array::from_fn(|i| V3::from(l[i].axis)),
            links: std::array::from_fn(|i| Body::new(l[i].mass, l[i].com, l[i].inertia)),
            hand: Body::new(f.hand.mass, f.hand.com, f.hand.inertia),
            armature: V7::from_fn(|i, _| l[i].armature),
            damping: V7::from_fn(|i, _| l[i].damping),
            q_min: std::array::from_fn(|i| l[i].q_min),
            q_max: std::array::from_fn(|i| l[i].q_max),
            qd_max: std::array::from_fn(|i| l[i].qd_max),
            qdd_max: std::array::from_fn(|i| l[i].qdd_max),
            tau_max: std::array::from_fn(|i| l[i].tau_max),
            tcp: Pose::new(f.tcp.p, f.tcp.q),
            ft: Pose::new(f.ft.p, f.ft.q),
            capsules: f.capsules,
            home: f.home,
        })
    }

    pub fn kin(&self, q: &[f64; 7]) -> Kin {
        let (mut r, mut p) = (M3::identity(), V3::zeros());
        let mut k = Kin { r: [r; 7], p: [p; 7], z: [p; 7] };
        for i in 0..7 {
            p += r * self.parent[i].1;
            r *= self.parent[i].0;
            k.z[i] = r * self.axis[i];
            r *= turn(&self.axis[i], q[i]);
            (k.r[i], k.p[i]) = (r, p);
        }
        k
    }

    pub(crate) fn mount(&self, i: usize) -> &(M3, V3) {
        &self.parent[i]
    }

    pub fn tool(&self, k: &Kin) -> Pose {
        frame7(k) * self.tcp
    }

    pub fn within_limits(&self, q: &[f64; 7]) -> bool {
        (0..7).all(|i| q[i] >= self.q_min[i] && q[i] <= self.q_max[i])
    }
}

pub fn frame7(k: &Kin) -> Pose {
    let r = &k.r[6];
    Pose::from_matrix(k.p[6].into(), std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)])))
}

impl Kin {
    pub fn jacobian(&self, x: &V3) -> J67 {
        let mut j = J67::zeros();
        for i in 0..7 {
            j.fixed_view_mut::<3, 1>(0, i).copy_from(&self.z[i].cross(&(x - self.p[i])));
            j.fixed_view_mut::<3, 1>(3, i).copy_from(&self.z[i]);
        }
        j
    }

    pub fn mass_matrix(&self, bodies: &[Body; 7], armature: &V7) -> M7 {
        let mut m = M7::from_diagonal(armature);
        let mut tail = Body { mass: 0.0, com: V3::zeros(), inertia: M3::zeros() };
        for j in (0..7).rev() {
            tail = self.world(bodies, j).join(&tail);
            let f = self.z[j].cross(&(tail.com - self.p[j])) * tail.mass;
            let n = tail.inertia * self.z[j];
            for i in 0..=j {
                let v = self.z[i].dot(&(n + (tail.com - self.p[i]).cross(&f)));
                m[(i, j)] += v;
                if i != j {
                    m[(j, i)] += v;
                }
            }
        }
        m
    }

    fn world(&self, bodies: &[Body; 7], i: usize) -> Body {
        let (r, b) = (&self.r[i], &bodies[i]);
        Body { mass: b.mass, com: self.p[i] + r * b.com, inertia: r * b.inertia * r.transpose() }
    }

    fn propagate(&self, i: usize, s: &mut Motion, prev: &mut V3, qd: f64, qdd: f64) {
        let r = self.p[i] - *prev;
        *prev = self.p[i];
        s.a += s.dw.cross(&r) + s.w.cross(&s.w.cross(&r));
        s.dw += self.z[i] * qdd + s.w.cross(&(self.z[i] * qd));
        s.w += self.z[i] * qd;
    }

    pub fn rnea(&self, bodies: &[Body; 7], armature: &V7, qd: &V7, qdd: &V7) -> V7 {
        let mut s = Motion { w: V3::zeros(), dw: V3::zeros(), a: V3::new(0.0, 0.0, GRAVITY) };
        let mut prev = V3::zeros();
        let mut load = [(V3::zeros(), V3::zeros()); 7];
        for i in 0..7 {
            self.propagate(i, &mut s, &mut prev, qd[i], qdd[i]);
            load[i] = push(&self.world(bodies, i), &self.p[i], &s);
        }
        let (mut f, mut n) = (V3::zeros(), V3::zeros());
        let mut tau = armature.component_mul(qdd);
        for i in (0..7).rev() {
            if i < 6 {
                n += (self.p[i + 1] - self.p[i]).cross(&f);
            }
            f += load[i].0;
            n += load[i].1;
            tau[i] += self.z[i].dot(&n);
        }
        tau
    }

    pub fn motion(&self, x: &V3, qd: &V7, qdd: &V7) -> Motion {
        let mut s = Motion { w: V3::zeros(), dw: V3::zeros(), a: V3::new(0.0, 0.0, GRAVITY) };
        let mut prev = V3::zeros();
        for i in 0..7 {
            self.propagate(i, &mut s, &mut prev, qd[i], qdd[i]);
        }
        let r = x - self.p[6];
        s.a += s.dw.cross(&r) + s.w.cross(&s.w.cross(&r));
        s
    }
}

/// Force, and moment about `o`, that keep body `b` (in W) moving with `s`, the motion of point `o`.
pub fn push(b: &Body, o: &V3, s: &Motion) -> (V3, V3) {
    let c = b.com - o;
    let f = (s.a + s.dw.cross(&c) + s.w.cross(&s.w.cross(&c))) * b.mass;
    let n = b.inertia * s.dw + s.w.cross(&(b.inertia * s.w)) + c.cross(&f);
    (f, n)
}
