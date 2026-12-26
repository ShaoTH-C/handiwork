//! Two flat faces pressed on each other: a disc and a round opening.

use crate::jam::Jam;

pub type V2 = [f64; 2];

pub fn add(a: V2, b: V2) -> V2 {
    [a[0] + b[0], a[1] + b[1]]
}

pub fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}

pub fn scale(a: V2, s: f64) -> V2 {
    [a[0] * s, a[1] * s]
}

pub fn dot(a: V2, b: V2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub fn norm(a: V2) -> f64 {
    dot(a, a).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rim {
    pub disc: f64,
    pub open: f64,
    /// the held part carries the opening
    pub bore: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    Solid,
    Cusp,
}

impl Rim {
    pub fn clearance(&self) -> f64 {
        self.open - self.disc
    }

    /// Contact point from the disc centre, None when the disc fits through; the gap closes along the unit vector `u`.
    pub fn touch(&self, delta: V2, u: V2) -> Option<(V2, Touch)> {
        let (r, open) = (self.disc, self.open);
        let d2 = dot(delta, delta);
        if d2 <= (open - r) * (open - r) {
            return None;
        }
        let e = scale(u, r);
        let a = sub(e, delta);
        if dot(a, a) >= open * open {
            return Some((e, Touch::Solid));
        }
        let d = d2.sqrt();
        let n = scale(delta, 1.0 / d);
        let x = (d2 + r * r - open * open) / (2.0 * d);
        let y = (r * r - x * x).max(0.0).sqrt();
        let y = if u[1] * n[0] - u[0] * n[1] >= 0.0 { y } else { -y };
        Some(([x * n[0] - y * n[1], x * n[1] + y * n[0]], Touch::Cusp))
    }

    /// Centre of pressure from the tip centre `p` when the part would fit at `g`.
    pub fn reading(&self, g: V2, p: V2, u: V2) -> Option<(V2, Touch)> {
        let s = sub(g, p);
        if self.bore {
            self.touch(scale(s, -1.0), u).map(|(k, t)| (add(s, k), t))
        } else {
            self.touch(s, u)
        }
    }
}

pub fn centre_of_pressure(w: &[f64; 6]) -> V2 {
    [-w[4] / w[2], w[3] / w[2]]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Contact {
    #[default]
    Free = 0,
    Surface = 1,
    Edge = 2,
    In = 3,
    TwoPoint = 4,
    Jammed = 5,
    Seated = 6,
}

#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub press: f64,
    /// height of the tip centre over the face, minus what the present lean explains
    pub sink: f64,
    pub depth: f64,
    pub seat: f64,
    /// into the feature, m/s
    pub speed: f64,
    pub still: f64,
    pub touch: Option<Touch>,
    pub jam: Option<Jam>,
}

pub const CAUGHT: f64 = 0.8e-3;
pub const SLOW: f64 = 0.2e-3;
const SEAT_TOL: f64 = 1e-3;

impl Probe {
    pub fn state(&self) -> Contact {
        if self.depth > self.seat - SEAT_TOL && self.press > 2.0 && self.speed.abs() < SLOW {
            return Contact::Seated;
        }
        if self.sink < -CAUGHT {
            let short = self.depth < self.seat - SEAT_TOL;
            return match self.jam {
                Some(j) if j.index >= 1.0 => Contact::Jammed,
                _ if short && self.still > 0.3 && self.press > 2.0 => Contact::Jammed,
                Some(_) => Contact::TwoPoint,
                None => Contact::In,
            };
        }
        match self.touch {
            _ if self.press < 1.0 => Contact::Free,
            Some(Touch::Cusp) => Contact::Edge,
            _ => Contact::Surface,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hw_types::{fm, Pcg32};
    use std::f64::consts::PI;

    fn on_disc_not_in_opening(q: V2, delta: V2, rim: &Rim) -> bool {
        let a = sub(q, delta);
        norm(q) <= rim.disc + 1e-12 && norm(a) >= rim.open - 1e-12
    }

    fn furthest(delta: V2, u: V2, rim: &Rim) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for i in 0..7200 {
            let (s, c) = fm::sin_cos(2.0 * PI * f64::from(i) / 7200.0);
            for q in [[rim.disc * c, rim.disc * s], [delta[0] + rim.open * c, delta[1] + rim.open * s]] {
                if on_disc_not_in_opening(q, delta, rim) {
                    best = best.max(dot(q, u));
                }
            }
        }
        best
    }

    #[test]
    fn touch_is_the_furthest_supported_point() {
        let mut g = Pcg32::new(5);
        for (disc, open) in [(8e-3, 8.5e-3), (8e-3, 8.1e-3), (4e-3, 4.5e-3), (10.1e-3, 10.4e-3)] {
            let rim = Rim { disc, open, bore: false };
            for _ in 0..60 {
                let (a, b) = (g.uniform(0.0, 2.0 * PI), g.uniform(0.0, 2.0 * PI));
                let d = g.uniform(open - disc + 1e-5, 1.2 * (disc + open));
                let (delta, u) = ([d * fm::cos(a), d * fm::sin(a)], [fm::cos(b), fm::sin(b)]);
                let (k, _) = rim.touch(delta, u).unwrap();
                assert!(on_disc_not_in_opening(k, delta, &rim));
                assert!((dot(k, u) - furthest(delta, u, &rim)).abs() < 2e-5, "{delta:?} {u:?}");
            }
        }
    }

    #[test]
    fn a_bore_sees_the_shaft_from_every_side() {
        let rim = Rim { disc: 4e-3, open: 4.5e-3, bore: true };
        let (g, p) = ([6e-3, -9e-3], [0.0, 0.0]);
        for u in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]] {
            let (c, t) = rim.reading(g, p, u).unwrap();
            assert_eq!(t, Touch::Solid);
            assert!(norm(sub(c, add(g, scale(u, 4e-3)))) < 1e-12);
        }
    }

    #[test]
    fn states() {
        let p = Probe { press: 5.0, sink: 0.0, depth: 0.0, seat: 0.025, speed: 0.0, still: 0.0, touch: None, jam: None };
        let jam = |index| Some(Jam { index, forces: [1.0, 1.0] });
        assert_eq!(Probe { press: 0.2, ..p }.state(), Contact::Free);
        assert_eq!(p.state(), Contact::Surface);
        assert_eq!(Probe { touch: Some(Touch::Cusp), ..p }.state(), Contact::Edge);
        let q = Probe { sink: -4e-3, depth: 4e-3, speed: 0.02, ..p };
        assert_eq!(q.state(), Contact::In);
        assert_eq!(Probe { jam: jam(0.4), ..q }.state(), Contact::TwoPoint);
        assert_eq!(Probe { jam: jam(1.2), ..q }.state(), Contact::Jammed);
        assert_eq!(Probe { speed: 0.0, still: 0.4, ..q }.state(), Contact::Jammed);
        assert_eq!(Probe { depth: 0.0246, speed: 0.0, still: 0.4, ..q }.state(), Contact::Seated);
    }
}
