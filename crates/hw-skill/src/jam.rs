//! Two-point contact of a round part in a bore, in the plane of tilt.

use crate::contact::{dot, norm, V2};

/// What the arm does to the part, reduced to the tip centre: x across, z out of the hole.
#[derive(Clone, Copy, Debug)]
pub struct Planar {
    pub fx: f64,
    pub push: f64,
    pub m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jam {
    /// friction over push, 1 and more means stuck
    pub index: f64,
    /// at the mouth and at the tip corner
    pub forces: [f64; 2],
}

/// None when the wrench does not press the part against two opposite points. `l` depth, `r` radius, `mu` friction.
pub fn two_point(w: Planar, l: f64, r: f64, mu: f64) -> Option<Jam> {
    if l <= 0.0 || w.push <= 0.0 {
        return None;
    }
    let one = |fx: f64, m: f64| {
        let a = (m - mu * r * fx) / l;
        let b = a - fx;
        (a > 0.0 && b > 0.0).then(|| Jam { index: mu * (a + b) / w.push, forces: [a, b] })
    };
    one(w.fx, w.m).or_else(|| one(-w.fx, -w.m))
}

/// `w` is the wrench of the environment on the part about its tip, in C.
pub fn from_wrench(w: &[f64; 6], l: f64, r: f64, mu: f64) -> Option<Jam> {
    let m: V2 = [-w[3], -w[4]];
    let size = norm(m);
    if size < 0.02 {
        return None;
    }
    let x = [m[1] / size, -m[0] / size];
    two_point(Planar { fx: -dot([w[0], w[1]], x), push: w[2], m: size }, l, r, mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hw_types::Pcg32;

    // weights on the four cone edges: two equations, so optima have two edges in use
    fn holds(fx: f64, m: f64, l: f64, r: f64, mu: f64) -> Option<f64> {
        let point = |x: f64, z: f64, side: f64, t: f64| [side, z * side - x * t, t];
        let g = [point(r, l, -1.0, mu), point(r, l, -1.0, -mu), point(-r, 0.0, 1.0, mu), point(-r, 0.0, 1.0, -mu)];
        let mut best: Option<f64> = None;
        for i in 0..4 {
            for j in i + 1..4 {
                let det = g[i][0] * g[j][1] - g[j][0] * g[i][1];
                if det.abs() < 1e-12 {
                    continue;
                }
                let a = (-fx * g[j][1] + m * g[j][0]) / det;
                let b = (-m * g[i][0] + fx * g[i][1]) / det;
                if a >= 0.0 && b >= 0.0 {
                    let z = a * g[i][2] + b * g[j][2];
                    best = Some(best.map_or(z, |v: f64| v.max(z)));
                }
            }
        }
        best
    }

    #[test]
    fn agrees_with_statics() {
        let mut g = Pcg32::new(9);
        let (mut two, mut stuck) = (0, 0);
        for _ in 0..10_000 {
            let r = g.uniform(3e-3, 12e-3);
            let mu = g.uniform(0.05, 0.5);
            let l = 2.0 * r * mu * g.uniform(1.05, 6.0);
            let w = Planar { fx: g.uniform(-10.0, 10.0), push: g.uniform(1.0, 20.0), m: g.uniform(-0.25, 0.25) };
            let Some(jam) = two_point(w, l, r, mu) else { continue };
            two += 1;
            let limit = holds(w.fx, w.m, l, r, mu).into_iter().chain(holds(-w.fx, -w.m, l, r, mu)).fold(0.0, f64::max);
            assert!((jam.index * w.push - limit).abs() < 1e-9 * (1.0 + limit), "{w:?} l {l} r {r} mu {mu}");
            stuck += usize::from(jam.index >= 1.0);
        }
        assert!(two > 4000 && stuck > 500, "{two} {stuck}");
    }

    #[test]
    fn whitney_line() {
        let (l, r, mu) = (0.012, 0.008, 0.3);
        let lambda = l / (2.0 * r * mu);
        for q in [-0.2, 0.0, 0.3, 1.0] {
            let push = 10.0;
            let m = r * push * (lambda + mu * (1.0 + lambda) * q);
            let j = two_point(Planar { fx: q * push, push, m }, l, r, mu).unwrap();
            assert!((j.index - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn any_tilt_direction() {
        let base = [0.8, 0.0, 10.0, 0.0, -0.09, 0.0];
        let want = from_wrench(&base, 0.01, 0.008, 0.3).unwrap();
        for k in 1..12 {
            let (s, c) = hw_types::fm::sin_cos(0.5 * f64::from(k));
            let w = [c * base[0], s * base[0], 10.0, -s * base[4], c * base[4], 0.0];
            let j = from_wrench(&w, 0.01, 0.008, 0.3).unwrap();
            assert!((j.index - want.index).abs() < 1e-12);
        }
    }
}
