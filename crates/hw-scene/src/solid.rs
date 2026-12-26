use hw_types::{
    fm,
    v3::{self, V3},
    Pose,
};
use std::f64::consts::PI;

pub type P2 = [f64; 2];

pub const STEEL: f64 = 7850.0;
pub const BRASS: f64 = 8500.0;
pub const STAVES: usize = 24;

pub enum Shape {
    Cylinder { r: f64, half: f64 },
    Box([f64; 3]),
    Mesh(usize),
}

/// Class of the geom in the MJCF, see the table in `mjcf.rs`.
#[derive(Clone, Copy, PartialEq)]
pub enum Touch {
    Ground,
    Solid,
    Mate,
    Ridge,
    Ring,
    Hull,
    Guard,
    Show,
}

pub struct Geom {
    pub shape: Shape,
    pub pose: Pose,
    pub touch: Touch,
    pub look: &'static str,
}

#[derive(Default)]
pub struct Solid {
    pub meshes: Vec<Vec<V3>>,
    pub geoms: Vec<Geom>,
    pub mass: Moments,
}

impl Solid {
    pub fn add(&mut self, shape: Shape, pose: Pose, touch: Touch, look: &'static str) {
        self.geoms.push(Geom { shape, pose, touch, look });
    }

    pub fn cylinder(&mut self, c: P2, r: f64, z: P2, touch: Touch, look: &'static str) {
        let pose = Pose::new([c[0], c[1], 0.5 * (z[0] + z[1])], [1.0, 0.0, 0.0, 0.0]);
        self.add(Shape::Cylinder { r, half: 0.5 * (z[1] - z[0]) }, pose, touch, look);
    }

    pub fn cuboid(&mut self, c: P2, half: P2, z: P2, touch: Touch, look: &'static str) {
        let pose = Pose::new([c[0], c[1], 0.5 * (z[0] + z[1])], [1.0, 0.0, 0.0, 0.0]);
        self.add(Shape::Box([half[0], half[1], 0.5 * (z[1] - z[0])]), pose, touch, look);
    }

    pub fn mesh(&mut self, v: Vec<V3>) -> usize {
        self.meshes.push(v);
        self.meshes.len() - 1
    }

    pub fn hull(&mut self, v: Vec<V3>, at: Pose, touch: Touch, look: &'static str) {
        let m = self.mesh(v);
        self.add(Shape::Mesh(m), at, touch, look);
    }

    /// Prism over `rim` with a round bore, cut into convex staves. The staves touch the bore circle in the middle.
    pub fn ring(&mut self, at: Pose, bore: f64, rim: &[P2], z: P2, touch: Touch, look: &'static str) {
        for s in staves(bore, rim) {
            self.hull(prism(&s, &s, z), at, touch, look);
        }
    }
}

pub fn prism(bottom: &[P2], top: &[P2], z: P2) -> Vec<V3> {
    let lift = |s: &[P2], h: f64| s.iter().map(|p| [p[0], p[1], h]).collect::<Vec<_>>();
    [lift(bottom, z[0]), lift(top, z[1])].concat()
}

pub fn polar(r: f64, a: f64) -> P2 {
    let (s, c) = fm::sin_cos(a);
    [r * c, r * s]
}

/// Regular polygon around a circle of radius `r`, first corner at `phase`.
pub fn polygon(n: usize, r: f64, phase: f64) -> Vec<P2> {
    let a = PI / n as f64;
    (0..n).map(|k| polar(r / fm::cos(a), phase + 2.0 * a * k as f64)).collect()
}

pub fn square(half: f64) -> Vec<P2> {
    vec![[half, half], [-half, half], [-half, -half], [half, -half]]
}

/// Where the ray at angle `a` leaves a polygon around the origin.
fn on_rim(rim: &[P2], a: f64) -> P2 {
    let d = polar(1.0, a);
    let mut best = 0.0;
    for (i, p) in rim.iter().enumerate() {
        let q = rim[(i + 1) % rim.len()];
        let e = [q[0] - p[0], q[1] - p[1]];
        let det = e[0] * d[1] - e[1] * d[0];
        if det.abs() < 1e-15 {
            continue;
        }
        let u = (p[1] * d[0] - p[0] * d[1]) / det;
        let t = (e[0] * p[1] - e[1] * p[0]) / det;
        if (-1e-9..=1.0 + 1e-9).contains(&u) && t > best {
            best = t;
        }
    }
    [best * d[0], best * d[1]]
}

pub fn staves(bore: f64, rim: &[P2]) -> Vec<Vec<P2>> {
    let step = 2.0 * PI / STAVES as f64;
    let inner = bore / fm::cos(0.5 * step);
    let mut corners: Vec<(f64, P2)> = rim.iter().map(|p| (fm::atan2(p[1], p[0]).rem_euclid(2.0 * PI), *p)).collect();
    corners.sort_by(|a, b| a.0.total_cmp(&b.0));
    (0..STAVES)
        .map(|k| {
            let (a, b) = (step * k as f64, step * (k + 1) as f64);
            let mut s = vec![polar(inner, a), on_rim(rim, a)];
            s.extend(corners.iter().filter(|c| c.0 > a + 1e-6 && c.0 < b - 1e-6).map(|c| c.1));
            s.extend([on_rim(rim, b), polar(inner, b)]);
            s
        })
        .collect()
}

/// Mass, first and second moments about the origin; bodies add, holes subtract.
#[derive(Clone, Copy, Default)]
pub struct Moments {
    pub m: f64,
    h: V3,
    /// xx yy zz xy xz yz
    s: [f64; 6],
}

impl Moments {
    pub fn cylinder(r: f64, z: P2, density: f64) -> Moments {
        let l = z[1] - z[0];
        let m = density * PI * r * r * l;
        let c = 0.5 * (z[0] + z[1]);
        let xx = 0.25 * m * r * r;
        Moments { m, h: [0.0, 0.0, m * c], s: [xx, xx, m * (c * c + l * l / 12.0), 0.0, 0.0, 0.0] }
    }

    pub fn prism(p: &[P2], z: P2, density: f64) -> Moments {
        let (mut a, mut cx, mut cy, mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, u) in p.iter().enumerate() {
            let v = p[(i + 1) % p.len()];
            let k = u[0] * v[1] - v[0] * u[1];
            a += k / 2.0;
            cx += (u[0] + v[0]) * k / 6.0;
            cy += (u[1] + v[1]) * k / 6.0;
            xx += (u[0] * u[0] + u[0] * v[0] + v[0] * v[0]) * k / 12.0;
            yy += (u[1] * u[1] + u[1] * v[1] + v[1] * v[1]) * k / 12.0;
            xy += (u[0] * v[1] + 2.0 * (u[0] * u[1] + v[0] * v[1]) + v[0] * u[1]) * k / 24.0;
        }
        let l = density * (z[1] - z[0]);
        let z1 = 0.5 * density * (z[1] * z[1] - z[0] * z[0]);
        let z2 = density * (z[1] * z[1] * z[1] - z[0] * z[0] * z[0]) / 3.0;
        Moments { m: a * l, h: [cx * l, cy * l, a * z1], s: [xx * l, yy * l, a * z2, xy * l, cx * z1, cy * z1] }
    }

    pub fn plus(self, o: Moments) -> Moments {
        self.sum(o, 1.0)
    }

    pub fn minus(self, o: Moments) -> Moments {
        self.sum(o, -1.0)
    }

    fn sum(self, o: Moments, k: f64) -> Moments {
        Moments { m: self.m + k * o.m, h: v3::add(self.h, v3::scale(o.h, k)), s: std::array::from_fn(|i| self.s[i] + k * o.s[i]) }
    }

    pub fn at(self, p: V3) -> Moments {
        let (m, h) = (self.m, self.h);
        let e = |i: usize, j: usize| h[i] * p[j] + p[i] * h[j] + m * p[i] * p[j];
        let d = [e(0, 0), e(1, 1), e(2, 2), e(0, 1), e(0, 2), e(1, 2)];
        Moments { m, h: v3::add(h, v3::scale(p, m)), s: std::array::from_fn(|i| self.s[i] + d[i]) }
    }

    pub fn com(&self) -> V3 {
        v3::scale(self.h, 1.0 / self.m)
    }

    /// About the centre of mass: xx yy zz xy xz yz.
    pub fn inertia(&self) -> [f64; 6] {
        let s = self.at(v3::scale(self.com(), -1.0)).s;
        [s[1] + s[2], s[0] + s[2], s[0] + s[1], -s[3], -s[4], -s[5]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staves_fill_the_block() {
        let rim = square(0.035);
        let s = staves(0.0085, &rim);
        let area: f64 = s.iter().map(|p| Moments::prism(p, [0.0, 1.0], 1.0).m).sum();
        let bore = Moments::prism(&polygon(STAVES, 0.0085, 0.0), [0.0, 1.0], 1.0).m;
        assert!((area - (0.07 * 0.07 - bore)).abs() < 1e-12);
        for p in &s {
            for i in 0..p.len() {
                let (a, b, c) = (p[i], p[(i + 1) % p.len()], p[(i + 2) % p.len()]);
                assert!((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > 1e-10);
            }
        }
    }

    #[test]
    fn moments_of_simple_bodies() {
        let b = Moments::prism(&square(0.1), [0.0, 0.3], 1000.0).at([0.0, 0.0, 0.5]);
        assert!((b.m - 12.0).abs() < 1e-12 && (b.com()[2] - 0.65).abs() < 1e-12);
        let i = b.inertia();
        assert!((i[0] - 12.0 * (0.04 + 0.09) / 12.0).abs() < 1e-12 && (i[2] - 12.0 * 0.08 / 12.0).abs() < 1e-12);
        let (c, p) = (Moments::cylinder(0.01, [0.0, 0.05], 1.0), Moments::prism(&polygon(400, 0.01, 0.0), [0.0, 0.05], 1.0));
        assert!((c.m / p.m - 1.0).abs() < 1e-4 && (c.inertia()[0] / p.inertia()[0] - 1.0).abs() < 1e-4);
    }
}
