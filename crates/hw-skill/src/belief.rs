//! Where the held part has to go: a grid over the goal of its tip, with the in-hand offset in each cell.

use crate::contact::{add, dot, norm, sub, Rim, V2};
use hw_types::fm;
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;

/// xx, xy, yy
pub type Sym2 = [f64; 3];

const CELL: f64 = 0.25e-3;
const MOST: f64 = 96.0;
pub const TICKS_PER_READING: usize = 20;
const SIGMA_Z: f64 = 0.03e-3;
/// of the height zero: at the first touch, and per reading
const SIGMA_Z0: f64 = 0.1e-3;
const DRIFT_Z0: f64 = 5e-6;
const OUTLIER: f64 = 0.02;
const OUTLIER_SPACE: f64 = 4e-7; // 20 x 20 x 1 mm
/// share of the prior that a mate outside of the band keeps
const OUTSIDE: f64 = 1e-3;
/// a wrong conclusion is given up after a few readings that do not fit
const FLOOR: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// centre of pressure from the believed tip centre `p`, and its standard deviation
    pub c: V2,
    pub noise: f64,
    pub p: V2,
    /// towards the lowest point of the part, and the sine of the lean
    pub u: V2,
    pub lean: f64,
    /// height of the believed tip centre over the face
    pub z: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Estimate {
    /// goal of the tip centre in C
    pub mean: V2,
    pub cov: Sym2,
    /// true minus believed tip centre
    pub offset: V2,
    /// height of the face over what was taken for it
    pub zero: f64,
    /// larger principal standard deviation of the goal
    pub sigma: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BeliefView {
    pub origin: V2,
    pub cell: f64,
    pub nx: usize,
    pub ny: usize,
    pub data: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    w: f64,
    top: f64,
    x: V2,
    xx: Sym2,
    o: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct Pass {
    r: Reading,
    si: Matrix3<f64>,
    k: Matrix3<f64>,
    peak: f64,
    next: usize,
    sums: Sums,
}

#[derive(Clone, Debug)]
pub struct Belief {
    pub rim: Rim,
    pub origin: V2,
    cell: f64,
    nx: usize,
    centre: V2,
    band: f64,
    /// what the readings say about each cell, and that times the prior
    w: Vec<f64>,
    v: Vec<f64>,
    /// in-hand offset and height zero, given the goal
    o: Vec<Vector3<f64>>,
    cov: Matrix3<f64>,
    top: f64,
    pass: Option<Pass>,
    est: Estimate,
    pub readings: u32,
}

/// Chance that a value with standard deviation `s` lies within the band, as a ramp: where it ends and its slope.
fn ramp(band: f64, s: f64) -> V2 {
    let s = 1.5 * s + 0.3e-3;
    [band + s, 0.5 / s]
}

#[inline]
fn inside(x: f64, [end, slope]: V2) -> f64 {
    ((end - x.abs()) * slope).clamp(OUTSIDE, 1.0)
}

pub fn larger_sigma(s: &Sym2) -> f64 {
    let (m, d) = (0.5 * (s[0] + s[2]), 0.5 * (s[0] - s[2]));
    (m + (d * d + s[1] * s[1]).sqrt()).max(0.0).sqrt()
}

/// Covariance with standard deviations `along` the unit vector `e` and `across` it.
pub fn oriented(e: V2, along: f64, across: f64) -> Sym2 {
    let (a, b) = (along * along, across * across);
    [a * e[0] * e[0] + b * e[1] * e[1], (a - b) * e[0] * e[1], a * e[1] * e[1] + b * e[0] * e[0]]
}

impl Belief {
    /// The mate lies within +-`band` of `centre`, the tip is off in the hand with covariance `cov_o`.
    pub fn new(rim: Rim, centre: V2, band: f64, cov_o: Sym2) -> Belief {
        let s = [cov_o[0].sqrt(), cov_o[2].sqrt()];
        let span = 2.0 * (band + 2.0 * s[0].max(s[1]) + 1e-3);
        let cell = CELL.max(span / MOST);
        let n = (span / cell).ceil() as usize;
        let side = 0.5 * cell * (n - 1) as f64;
        let prior = |k: usize, s: f64| inside(cell * k as f64 - side, ramp(band, s));
        let (wx, wy): (Vec<f64>, Vec<f64>) = (0..n).map(|k| (prior(k, s[0]), prior(k, s[1]))).unzip();
        let var = band * band / 3.0 + s[0].max(s[1]) * s[0].max(s[1]);
        Belief {
            rim,
            origin: [centre[0] - side, centre[1] - side],
            cell,
            nx: n,
            centre,
            band,
            w: vec![1.0; n * n],
            v: (0..n * n).map(|i| wx[i % n] * wy[i / n]).collect(),
            o: vec![Vector3::zeros(); n * n],
            cov: Matrix3::new(cov_o[0], cov_o[1], 0.0, cov_o[1], cov_o[2], 0.0, 0.0, 0.0, SIGMA_Z0 * SIGMA_Z0),
            top: 1.0,
            pass: None,
            est: Estimate { mean: centre, cov: [var, 0.0, var], sigma: var.sqrt(), ..Estimate::default() },
            readings: 0,
        }
    }

    pub fn estimate(&self) -> &Estimate {
        &self.est
    }

    #[inline]
    fn cell(&self, i: usize) -> V2 {
        [self.origin[0] + self.cell * (i % self.nx) as f64, self.origin[1] + self.cell * (i / self.nx) as f64]
    }

    pub fn observe(&mut self, r: Reading) {
        self.finish();
        self.cov[(2, 2)] += DRIFT_Z0 * DRIFT_Z0;
        // the leaning hand lifts the believed centre by the offset too
        let h = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, r.lean * r.u[0], r.lean * r.u[1], 1.0);
        let noise = Vector3::new(r.noise, r.noise, SIGMA_Z).map(|s| s * s);
        let ph = self.cov * h.transpose();
        let s = h * ph + Matrix3::from_diagonal(&noise);
        let Some(si) = s.try_inverse() else { return };
        let k = ph * si;
        let c = self.cov - k * ph.transpose();
        self.cov = 0.5 * (c + c.transpose());
        let space = (2.0 * PI) * (2.0 * PI * s.determinant()).sqrt();
        self.pass = Some(Pass { r, si, k, peak: (1.0 - OUTLIER) / space, next: 0, sums: Sums::default() });
        self.readings += 1;
    }

    pub fn busy(&self) -> bool {
        self.pass.is_some()
    }

    pub fn step(&mut self) {
        self.advance(self.w.len().div_ceil(TICKS_PER_READING));
    }

    pub fn finish(&mut self) {
        self.advance(self.w.len());
    }

    fn advance(&mut self, count: usize) {
        let Some(mut pass) = self.pass.take() else { return };
        let end = (pass.next + count).min(self.w.len());
        let base = OUTLIER / OUTLIER_SPACE;
        let (r, si, k) = (pass.r, pass.si, pass.k);
        let edge = [ramp(self.band, self.cov[(0, 0)].sqrt()), ramp(self.band, self.cov[(1, 1)].sqrt())];
        let norm = 1.0 / (self.top * (pass.peak + base));
        let mut s = pass.sums;
        for i in pass.next..end {
            let g = self.cell(i);
            let mut like = base;
            let o = &mut self.o[i];
            if let Some((c, _)) = self.rim.reading(g, r.p, r.u) {
                let c = add(c, [o[0], o[1]]);
                let nu = Vector3::new(r.c[0] - c[0], r.c[1] - c[1], r.z - r.lean * dot(c, r.u) - o[2]);
                let q = nu.dot(&(si * nu));
                if q < 36.0 {
                    let hit = pass.peak * fm::exp(-0.5 * q);
                    like += hit;
                    *o += k * nu * (hit / like);
                }
            }
            let w = (self.w[i] * like * norm).max(FLOOR);
            self.w[i] = w;
            s.top = s.top.max(w);
            // the goal and the offset add up to the mate, and that lies in the band
            let w = w * inside(g[0] + o[0] - self.centre[0], edge[0]) * inside(g[1] + o[1] - self.centre[1], edge[1]);
            self.v[i] = w;
            s.w += w;
            s.x = [s.x[0] + w * g[0], s.x[1] + w * g[1]];
            for a in 0..3 {
                s.o[a] += w * o[a];
            }
            s.xx[0] += w * g[0] * g[0];
            s.xx[1] += w * g[0] * g[1];
            s.xx[2] += w * g[1] * g[1];
        }
        pass.sums = s;
        pass.next = end;
        if end < self.w.len() {
            self.pass = Some(pass);
            return;
        }
        self.top = s.top;
        let m = [s.x[0] / s.w, s.x[1] / s.w];
        let q = self.cell * self.cell / 12.0;
        let cov = [s.xx[0] / s.w - m[0] * m[0] + q, s.xx[1] / s.w - m[0] * m[1], s.xx[2] / s.w - m[1] * m[1] + q];
        let o = s.o.map(|x| x / s.w);
        self.est = Estimate { mean: m, cov, offset: [o[0], o[1]], zero: o[2], sigma: larger_sigma(&cov) };
    }

    /// The tip is in, so the goal is where it is, give or take `sigma`.
    pub fn pin(&mut self, xy: V2, sigma: f64) {
        self.finish();
        let s2 = sigma * sigma + 0.3 * self.cell * self.cell;
        let near: Vec<f64> = (0..self.v.len())
            .map(|i| {
                let d = sub(self.cell(i), xy);
                fm::exp(-0.5 * dot(d, d) / s2)
            })
            .collect();
        let top = near.iter().zip(&self.v).fold(0.0, |m, (n, v)| f64::max(m, n * v));
        if top < 1e-200 {
            return;
        }
        let (mut sum, mut o) = (0.0, Vector3::zeros());
        for (i, n) in near.iter().enumerate() {
            self.v[i] *= n / top;
            sum += self.v[i];
            o += self.v[i] * self.o[i];
        }
        let o = o / sum;
        let var = sigma * sigma;
        self.est = Estimate { mean: xy, cov: [var, 0.0, var], offset: [o[0], o[1]], zero: o[2], sigma };
    }

    /// The mate, goal and in-hand offset together, and its larger standard deviation.
    pub fn mate(&self) -> (V2, f64) {
        let (mut w, mut x, mut xx) = (0.0, [0.0; 2], [0.0; 3]);
        for (i, v) in self.v.iter().enumerate() {
            let m = add(self.cell(i), [self.o[i][0], self.o[i][1]]);
            w += v;
            x = [x[0] + v * m[0], x[1] + v * m[1]];
            xx = [xx[0] + v * m[0] * m[0], xx[1] + v * m[0] * m[1], xx[2] + v * m[1] * m[1]];
        }
        let m = [x[0] / w, x[1] / w];
        let own = [self.cov[(0, 0)], self.cov[(0, 1)], self.cov[(1, 1)]];
        let cov = [xx[0] / w - m[0] * m[0] + own[0], xx[1] / w - m[0] * m[1] + own[1], xx[2] / w - m[1] * m[1] + own[2]];
        (m, larger_sigma(&cov))
    }

    /// Tip position within +-`limit` of the mean whose reach (`radius`) covers most of what is left.
    pub fn best_view(&self, radius: f64, limit: f64) -> V2 {
        const BLOCK: usize = 8;
        let nb = self.nx.div_ceil(BLOCK);
        let mut mass = vec![0.0; nb * nb];
        for (i, w) in self.v.iter().enumerate() {
            mass[i / self.nx / BLOCK * nb + i % self.nx / BLOCK] += w;
        }
        let at = |k: usize| self.cell * ((k * BLOCK) as f64 + 0.5 * (BLOCK - 1) as f64);
        let steps = (limit / 2.5e-3) as i32;
        let mut best = (0.0, self.est.mean);
        for iy in -steps..=steps {
            for ix in -steps..=steps {
                let c = add(self.est.mean, [2.5e-3 * f64::from(ix), 2.5e-3 * f64::from(iy)]);
                let mut sum = 0.0;
                for by in 0..nb {
                    let dy = self.origin[1] + at(by) - c[1];
                    for bx in 0..nb {
                        let dx = self.origin[0] + at(bx) - c[0];
                        if dx * dx + dy * dy < radius * radius {
                            sum += mass[by * nb + bx];
                        }
                    }
                }
                let value = sum * (1.0 - 0.5 * norm(sub(c, self.est.mean)));
                if value > best.0 {
                    best = (value, c);
                }
            }
        }
        best.1
    }

    /// Weight of the mate itself: the goal cells moved by their in-hand offset.
    pub fn view(&self) -> BeliefView {
        // the same spacing or twice that, anything between gives stripes
        let cell = if self.cell > 1.01 * CELL { self.cell } else { 2.0 * self.cell };
        let pad = 12;
        let n = (self.cell * self.nx as f64 / cell).ceil() as usize + 2 * pad;
        let origin = sub(self.origin, [cell * pad as f64; 2]);
        let mut sum = vec![0.0; n * n];
        let top = self.v.iter().copied().fold(0.0, f64::max);
        for (i, &w) in self.v.iter().enumerate() {
            if w <= 1e-6 * top {
                continue;
            }
            let h = sub(add(self.cell(i), [self.o[i][0], self.o[i][1]]), origin);
            let (fx, fy) = (h[0] / cell, h[1] / cell);
            if fx < 0.0 || fy < 0.0 {
                continue;
            }
            let (ix, iy) = (fx as usize, fy as usize);
            if ix + 1 >= n || iy + 1 >= n {
                continue;
            }
            let (ax, ay) = (fx - ix as f64, fy - iy as f64);
            sum[iy * n + ix] += w * (1.0 - ax) * (1.0 - ay);
            sum[iy * n + ix + 1] += w * ax * (1.0 - ay);
            sum[(iy + 1) * n + ix] += w * (1.0 - ax) * ay;
            sum[(iy + 1) * n + ix + 1] += w * ax * ay;
        }
        let top = sum.iter().copied().fold(0.0, f64::max).max(f64::MIN_POSITIVE);
        BeliefView { origin, cell, nx: n, ny: n, data: sum.iter().map(|x| (x / top) as f32).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact::scale;
    use hw_types::Pcg32;

    struct Trial {
        err: f64,
        nees: f64,
        offset_err: f64,
    }

    fn one_roll(rim: Rim, (near, far): (f64, f64), half: f64, g: &mut Pcg32) -> Trial {
        let (goal, o, e) = loop {
            let (d, a, b) = (g.uniform(near, far), g.uniform(0.0, 2.0 * PI), g.uniform(0.0, 2.0 * PI));
            let goal = [d * fm::cos(a), d * fm::sin(a)];
            let e = [fm::cos(b), fm::sin(b)];
            let o = add(scale(e, 3e-3 * g.normal()), scale([-e[1], e[0]], 0.3e-3 * g.normal()));
            if add(goal, o).iter().all(|x| x.abs() < half) {
                break (goal, o, e);
            }
        };
        let mut bel = Belief::new(rim, [0.0; 2], half, oriented(e, 3e-3, 0.3e-3));
        let start = g.uniform(0.0, 2.0 * PI);
        let (lean, z0) = (0.0523, 0.05e-3 * g.normal());
        for i in 0..40 {
            let ph = start + 2.0 * PI * f64::from(i) / 40.0;
            let u = [fm::cos(ph), fm::sin(ph)];
            let Some((k, _)) = rim.reading(goal, [0.0; 2], u) else { continue };
            let miss = [1e-3 * g.normal(), 1e-3 * g.normal()];
            let z = z0 + lean * dot(add(k, o), u) + 0.03e-3 * g.normal();
            bel.observe(Reading { c: add(add(k, o), miss), noise: 1e-3, p: [0.0; 2], u, lean, z });
        }
        bel.finish();
        let est = bel.estimate();
        let x = sub(est.mean, goal);
        let s = est.cov;
        let nees = 0.5 * (s[2] * x[0] * x[0] - 2.0 * s[1] * x[0] * x[1] + s[0] * x[1] * x[1]) / (s[0] * s[2] - s[1] * s[1]);
        Trial { err: norm(x), nees, offset_err: norm(sub(est.offset, o)) }
    }

    fn batch(name: &str, disc: f64, open: f64, bore: bool, d: (f64, f64), half: f64, n: usize) -> (f64, f64) {
        let mut g = Pcg32::new(11);
        let rim = Rim { disc, open, bore };
        let t: Vec<Trial> = (0..n).map(|_| one_roll(rim, d, half, &mut g)).collect();
        let good = t.iter().filter(|t| t.err < 0.8e-3).count() as f64 / n as f64;
        let nees = t.iter().map(|t| t.nees).sum::<f64>() / n as f64;
        let mut e: Vec<f64> = t.iter().map(|t| t.err).collect();
        let mut o: Vec<f64> = t.iter().map(|t| t.offset_err).collect();
        e.sort_by(f64::total_cmp);
        o.sort_by(f64::total_cmp);
        println!(
            "{name:<22} within 0.8 mm {:5.1} %  median {:.2}  p90 {:.2}  p99 {:.2} mm  nees {nees:.2}  offset p90 {:.2} mm",
            good * 100.0,
            e[n / 2] * 1e3,
            e[n * 9 / 10] * 1e3,
            e[n * 99 / 100] * 1e3,
            o[n * 9 / 10] * 1e3
        );
        (good, nees)
    }

    #[test]
    fn one_roll_finds_the_goal() {
        for (name, disc, open, bore, d, half) in [
            ("peg 16, 0.5 mm", 8e-3, 8.5e-3, false, (1.5e-3, 14e-3), 14e-3),
            ("peg 16, 0.1 mm", 8e-3, 8.1e-3, false, (1.5e-3, 14e-3), 14e-3),
            ("bore 9 on shaft 8", 4e-3, 4.5e-3, true, (1.5e-3, 7e-3), 7e-3),
            ("nut on pilot", 10.1e-3, 10.4e-3, true, (1.5e-3, 7e-3), 7e-3),
        ] {
            let (good, nees) = batch(name, disc, open, bore, d, half, 60);
            assert!(good >= 0.85 && (0.5..2.0).contains(&nees), "{name}");
        }
    }

    #[test]
    #[ignore = "prints the cost of a tick"]
    fn cost() {
        let rim = Rim { disc: 8e-3, open: 8.5e-3, bore: false };
        for band in [2.5e-3, 5e-3, 12.5e-3] {
            let mut b = Belief::new(rim, [0.0; 2], band, oriented([1.0, 0.0], (band / 1.7).min(4.5e-3), 0.3e-3));
            let (mut worst, start) = (0.0f64, std::time::Instant::now());
            for i in 0..2000 {
                if i % TICKS_PER_READING == 0 {
                    let a = f64::from(i as u32) * 2.0 * PI / 800.0;
                    let u = [fm::cos(a), fm::sin(a)];
                    let c = rim.reading([3e-3, 1e-3], [0.0; 2], u).map_or(u, |c| c.0);
                    b.observe(Reading { c, noise: 1e-3, p: [0.0; 2], u, lean: 0.0523, z: 0.0523 * dot(c, u) });
                }
                let t = std::time::Instant::now();
                b.step();
                worst = worst.max(t.elapsed().as_secs_f64());
            }
            println!(
                "band {:.1} mm, {} cells: {:.1} us per tick, longest {:.0} us",
                band * 1e3,
                b.w.len(),
                start.elapsed().as_secs_f64() / 2000.0 * 1e6,
                worst * 1e6
            );
        }
    }

    #[test]
    #[ignore = "heavy"]
    fn scan() {
        batch("peg 16, 0.5 mm", 8e-3, 8.5e-3, false, (1.5e-3, 14e-3), 14e-3, 200);
        batch("peg 16, 0.1 mm", 8e-3, 8.1e-3, false, (1.5e-3, 14e-3), 14e-3, 200);
        batch("bore 9 on shaft 8", 4e-3, 4.5e-3, true, (1.5e-3, 7e-3), 7e-3, 200);
        batch("nut on pilot", 10.1e-3, 10.4e-3, true, (1.5e-3, 7e-3), 7e-3, 200);
        for c in [0.5e-3, 0.1e-3] {
            for d in [1.5e-3, 3e-3, 5e-3, 7e-3, 9e-3, 11e-3, 13e-3, 14e-3] {
                batch(&format!("c {} d {}", c * 1e3, d * 1e3), 8e-3, 8e-3 + c, false, (d, d + 1e-6), 14e-3, 100);
            }
        }
        for d in [1.5e-3, 3e-3, 5e-3, 7e-3] {
            batch(&format!("bore d {}", d * 1e3), 4e-3, 4.5e-3, true, (d, d + 1e-6), 7e-3, 100);
            batch(&format!("nut d {}", d * 1e3), 10.1e-3, 10.4e-3, true, (d, d + 1e-6), 7e-3, 100);
        }
    }
}
