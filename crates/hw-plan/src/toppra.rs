use crate::spline::Spline;
use crate::{JointTraj, PlanError};
use hw_types::DT_CTRL;

pub const GRID: usize = 200;
/// so few waypoints do not mind noise of 1 mrad
const FEW: usize = 50;
/// so many times slower than through every second waypoint, and so many times more bends
const ROUGH: f64 = 1.2;
/// s, what takes longer is no move
const LONGEST: f64 = 600.0;

/// Speed and acceleration limits at one point of the path: |v| s' <= vmax, |v s'' + c s'^2| <= amax.
struct Station {
    v: [f64; 7],
    c: [f64; 7],
    top: f64,
}

impl Station {
    fn reach(&self, x: f64, amax: &[f64; 7]) -> (f64, f64) {
        let (mut lo, mut hi) = (-1e9f64, 1e9f64);
        for i in 0..7 {
            if self.v[i].abs() > 1e-12 {
                let (a, b) = ((-amax[i] - self.c[i] * x) / self.v[i], (amax[i] - self.c[i] * x) / self.v[i]);
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
        }
        (lo, hi)
    }

    /// Largest x from which some s'' keeps the limits and lands in 0..`next` one step of `ds` later.
    fn controllable(&self, next: f64, ds: f64, amax: &[f64; 7]) -> f64 {
        let mut x = self.top;
        let mut upper = vec![(next / (2.0 * ds), -1.0 / (2.0 * ds))];
        let mut lower = vec![(0.0, -1.0 / (2.0 * ds))];
        for i in 0..7 {
            let (v, c) = (self.v[i], self.c[i]);
            if v.abs() > 1e-12 {
                upper.push((amax[i] / v.abs(), -c / v));
                lower.push((-amax[i] / v.abs(), -c / v));
            } else if c != 0.0 {
                x = x.min(amax[i] / c.abs());
            }
        }
        for (p, r) in &upper {
            for (a, b) in &lower {
                if b > r {
                    x = x.min((p - a) / (b - r));
                }
            }
        }
        x.max(0.0)
    }
}

/// Time-optimal timing of a joint path by reachability analysis (Pham and Pham 2018), at rest at both ends. An error when noise
/// on the waypoints makes the move slower: a spline goes through all of them.
pub fn toppra(path: &[[f64; 7]], vmax: &[f64; 7], amax: &[f64; 7]) -> Result<JointTraj, PlanError> {
    let fine = |p: &[[f64; 7]]| Profile::new(p, vmax, amax, (5 * GRID).max(4 * p.len()));
    let every = |n: usize| -> Vec<[f64; 7]> { path.iter().step_by(n).chain(path.last()).copied().collect() };
    let all = fine(path)?;
    if path.len() <= FEW {
        return all.sampled(vmax, amax);
    }
    let half = fine(&every(2))?;
    let bends = |n: usize| -> f64 {
        let bend = |w: &[[f64; 7]]| (0..7).map(|k| (w[0][k] - 2.0 * w[n][k] + w[2 * n][k]).abs()).sum::<f64>();
        path.windows(2 * n + 1).step_by(n).map(bend).sum()
    };
    // half as much for a curve and for corners, twice as much for noise
    let noisy = bends(1) > ROUGH * bends(2);
    let rough = |by: f64| {
        if !noisy || by <= ROUGH || by.is_nan() {
            return Ok(());
        }
        let few = fine(&every(path.len().div_ceil(FEW)))?;
        Err(PlanError::Slow(by.max(all.duration() / few.duration())))
    };
    rough(all.duration() / half.duration())?;
    let out = all.sampled(vmax, amax)?;
    rough(out.duration() / half.sampled(vmax, amax)?.duration())?;
    Ok(out)
}

/// Squared speed along the path at even stations, and the acceleration between them.
pub struct Profile {
    spline: Spline,
    ds: f64,
    x: Vec<f64>,
    u: Vec<f64>,
}

impl Profile {
    pub fn new(path: &[[f64; 7]], vmax: &[f64; 7], amax: &[f64; 7], grid: usize) -> Result<Profile, PlanError> {
        if !path.iter().flatten().all(|x| x.is_finite()) || !vmax.iter().chain(amax).all(|x| *x > 0.0) {
            return Err(PlanError::Timing);
        }
        let mut s = vec![0.0];
        let mut y = vec![*path.first().ok_or(PlanError::Timing)?];
        for q in &path[1..] {
            let last = y[y.len() - 1];
            let d = (0..7).map(|i| (q[i] - last[i]) * (q[i] - last[i])).sum::<f64>().sqrt();
            if d > 1e-9 {
                s.push(s[s.len() - 1] + d);
                y.push(*q);
            }
        }
        let still = y.len() < 2;
        let spline = Spline::new(s, y);
        if still {
            return Ok(Profile { spline, ds: 0.0, x: vec![0.0], u: vec![] });
        }
        let ds = spline.len() / grid as f64;
        let stations: Vec<Station> = (0..=grid)
            .map(|i| {
                let (_, v, c) = spline.at(i as f64 * ds);
                let top = (0..7).map(|k| vmax[k] / v[k].abs().max(1e-12)).fold(f64::MAX, f64::min);
                Station { v, c, top: top * top }
            })
            .collect();

        let mut most = vec![0.0; grid + 1];
        for i in (0..grid).rev() {
            most[i] = stations[i].controllable(most[i + 1], ds, amax);
        }
        let mut x = vec![0.0; grid + 1];
        for i in 0..grid {
            let (_, hi) = stations[i].reach(x[i], amax);
            x[i + 1] = (x[i] + 2.0 * ds * hi).clamp(0.0, most[i + 1]);
            // a sharp corner may bring the path to a stop, but only for a moment
            if x[i + 1] + x[i] <= 0.0 {
                return Err(PlanError::Timing);
            }
        }
        let u = (0..grid).map(|i| (x[i + 1] - x[i]) / (2.0 * ds)).collect();
        Ok(Profile { spline, ds, x, u })
    }

    fn step(&self, i: usize) -> f64 {
        2.0 * self.ds / (self.x[i].sqrt() + self.x[i + 1].sqrt())
    }

    fn duration(&self) -> f64 {
        (0..self.u.len()).map(|i| self.step(i)).sum()
    }

    /// `slow` times slower, and how much more it still has to be.
    fn sample(&self, vmax: &[f64; 7], amax: &[f64; 7], slow: f64) -> (JointTraj, f64) {
        let Profile { spline, ds, x, u } = self;
        let mut out = JointTraj { dt: DT_CTRL, ..Default::default() };
        let mut worst = 0f64;
        let (mut i, mut t0) = (0, 0.0);
        for n in 0.. {
            let now = f64::from(n) * DT_CTRL / slow;
            while now - t0 > self.step(i) && i + 1 < u.len() {
                t0 += self.step(i);
                i += 1;
            }
            let t = now - t0;
            if t > self.step(i) {
                break;
            }
            let v = x[i].sqrt() + u[i] * t;
            let (q, dq, ddq) = spline.at(i as f64 * ds + (x[i].sqrt() + 0.5 * u[i] * t) * t);
            let qd = dq.map(|d| d * v / slow);
            let qdd: [f64; 7] = std::array::from_fn(|k| (dq[k] * u[i] + ddq[k] * v * v) / (slow * slow));
            for k in 0..7 {
                worst = worst.max(qd[k].abs() / vmax[k]).max((qdd[k].abs() / amax[k]).sqrt());
            }
            out.q.push(q);
            out.qd.push(qd);
            out.qdd.push(qdd);
        }
        out.q.push(spline.at(spline.len()).0);
        out.qd.push([0.0; 7]);
        out.qdd.push([0.0; 7]);
        (out, worst)
    }

    pub fn sampled(&self, vmax: &[f64; 7], amax: &[f64; 7]) -> Result<JointTraj, PlanError> {
        if self.u.is_empty() {
            return Ok(JointTraj { dt: DT_CTRL, q: vec![self.spline.y[0]], qd: vec![[0.0; 7]], qdd: vec![[0.0; 7]] });
        }
        let whole = self.duration();
        let sample = |slow: f64| {
            let fits = whole * slow < LONGEST;
            fits.then(|| self.sample(vmax, amax, slow)).ok_or(PlanError::Timing)
        };
        // the limits hold on the grid, between its points a curved path can exceed them by a percent
        let (mut out, mut worst) = sample(1.0)?;
        let mut slow = 1.0;
        for _ in 0..4 {
            if worst <= 1.0 {
                break;
            }
            slow *= worst * 1.0005;
            (out, worst) = sample(slow)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hw_types::{fm, Pcg32};

    const VMAX: [f64; 7] = [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61];
    const AMAX: [f64; 7] = [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0];

    #[test]
    fn straight_line_is_bang_bang() {
        let path: Vec<[f64; 7]> = (0..=20).map(|i| std::array::from_fn(|k| if k == 2 { f64::from(i) * 0.05 } else { 0.0 })).collect();
        for (v, a, t) in [(1.0, 4.0, 1.25), (10.0, 4.0, 1.0)] {
            let r = toppra(&path, &[v; 7], &[a; 7]).unwrap();
            assert!((r.duration() - t).abs() < 0.01 * t, "{} {t}", r.duration());
        }
    }

    #[test]
    fn limits_hold_on_random_paths() {
        let mut g = Pcg32::new(9);
        for _ in 0..100 {
            let f: [[f64; 4]; 7] = std::array::from_fn(|_| std::array::from_fn(|_| g.uniform(-1.0, 1.0)));
            let path: Vec<[f64; 7]> = (0..60)
                .map(|i| {
                    let t = f64::from(i) / 59.0;
                    std::array::from_fn(|k| f[k][0] * t + f[k][1] * t * t + f[k][2] * fm::sin(6.0 * t + f[k][3]))
                })
                .collect();
            let r = toppra(&path, &VMAX, &AMAX).unwrap();
            for i in 0..r.q.len() {
                for k in 0..7 {
                    let (v, a) = (r.qd[i][k].abs() / VMAX[k], r.qdd[i][k].abs() / AMAX[k]);
                    assert!(v <= 1.001 && a <= 1.001, "sample {i} of {}, joint {k}: speed {v:.4}, acceleration {a:.4}", r.q.len());
                    if i > 0 && i + 1 < r.q.len() - 1 {
                        let v = (r.q[i + 1][k] - r.q[i - 1][k]) / (2.0 * r.dt);
                        assert!((v - r.qd[i][k]).abs() < 0.02, "{v} {}", r.qd[i][k]);
                    }
                }
            }
            assert_eq!(r.q[0], path[0]);
            for k in 0..7 {
                assert!((r.q[r.q.len() - 1][k] - path[59][k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn waypoints_with_noise_are_refused() {
        let far = [1.2, -0.7, 0.9, -1.0, 0.6, 0.8, -1.1];
        let curve = |n: u32, digit: f64| -> Vec<[f64; 7]> {
            let at = |t: f64, k: usize| far[k] * t + 0.25 * (fm::sin(2.5 * t + k as f64) - fm::sin(k as f64));
            (0..n).map(|i| std::array::from_fn(|k| (digit * at(f64::from(i) / f64::from(n - 1), k)).round() / digit)).collect()
        };
        assert!(toppra(&curve(51, 1e4), &VMAX, &AMAX).unwrap().duration() < 0.95);
        assert!(matches!(toppra(&curve(201, 2e2), &VMAX, &AMAX), Err(PlanError::Slow(_))));
        let Err(PlanError::Slow(k)) = toppra(&curve(1001, 1e4), &VMAX, &AMAX) else { panic!("rounded to 0.1 mrad") };
        assert!(k > 4.0 && PlanError::Slow(k).to_string().contains(&format!("{k:.1} times")), "{k}");

        let line = |along: f64, aside: f64| {
            let mut q: Vec<[f64; 7]> = (0..=2000).map(|i| [0.0, 0.0, 1e-3 * f64::from(i), 0.0, 0.0, 0.0, 0.0]).collect();
            (q[777][2], q[777][3]) = (q[777][2] + along, aside);
            toppra(&q, &VMAX, &AMAX)
        };
        assert!(line(1e-4, 0.0).unwrap().duration() < 1.2);
        assert!(matches!(line(0.0, 1e-4), Err(PlanError::Slow(_))));
        assert!(matches!(line(f64::NAN, 0.0), Err(PlanError::Timing)));
        assert!(matches!(toppra(&curve(51, 1e4), &VMAX, &[1e-9; 7]), Err(PlanError::Timing)), "takes hours");
    }

    #[test]
    fn corners_are_no_noise() {
        let turns: Vec<[f64; 2]> =
            (0..20).map(|i| [0.3 * f64::from(u8::from(i % 4 == 1 || i % 4 == 2)), 0.02 * f64::from(i / 2)]).collect();
        for n in [5, 15, 25, 100] {
            let mut path = vec![[0.0; 7]];
            for w in turns.windows(2) {
                for x in (1..=n).map(|i| f64::from(i) / f64::from(n)) {
                    let [a, b] = [0, 1].map(|k| w[0][k] + x * (w[1][k] - w[0][k]));
                    path.push([a, b, 0.0, 0.0, 0.0, 0.0, 0.0]);
                }
            }
            assert!(toppra(&path, &VMAX, &AMAX).is_ok(), "{n}");
        }
    }
}
