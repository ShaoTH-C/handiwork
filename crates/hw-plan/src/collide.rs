use crate::Box3;
use hw_arm::Arm;
use hw_types::{v3, Pose};

pub fn segment_box(a: [f64; 3], b: [f64; 3], half: &[f64; 3]) -> f64 {
    let d = v3::sub(b, a);
    let outside = |t: f64| -> [f64; 3] {
        std::array::from_fn(|i| {
            let x = a[i] + t * d[i];
            x - x.clamp(-half[i], half[i])
        })
    };
    // slope of the squared distance: grows with t, linear between the crossings of the faces
    let slope = |t: f64| v3::dot(outside(t), d);
    let (mut lo, mut hi) = (0.0, 1.0);
    let t = if slope(0.0) >= 0.0 {
        0.0
    } else if slope(1.0) <= 0.0 {
        1.0
    } else {
        for i in 0..3 {
            for side in [-half[i], half[i]] {
                let t = (side - a[i]) / d[i];
                if t > lo && t < hi {
                    if slope(t) < 0.0 {
                        lo = t;
                    } else {
                        hi = t;
                    }
                }
            }
        }
        let (u, v) = (slope(lo), slope(hi));
        if v > u {
            lo - u * (hi - lo) / (v - u)
        } else {
            lo
        }
    };
    v3::norm(outside(t))
}

/// Negative inside, gaps above `cap` are reported as `cap`.
pub fn clearance(arm: &Arm, q: &[f64; 7], obstacles: &[Box3], cap: f64) -> f64 {
    let k = arm.model.kin(q);
    let mut best = cap;
    for c in &arm.model.capsules {
        let (r, p) = (&k.r[c.link], &k.p[c.link]);
        let at = |x: [f64; 3]| -> [f64; 3] { (p + r * nalgebra::Vector3::from(x)).into() };
        let (a, b) = (at(c.a), at(c.b));
        best = best.min(a[2].min(b[2]) - c.r);
        let mid = v3::scale(v3::add(a, b), 0.5);
        let reach = 0.5 * v3::norm(v3::sub(a, b)) + c.r;
        for o in obstacles {
            if v3::norm(v3::sub(mid, o.pose.p)) - v3::norm(o.half) - reach > best {
                continue;
            }
            let inv: Pose = o.pose.inv();
            best = best.min(segment_box(inv.apply(a), inv.apply(b), &o.half) - c.r);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use hw_types::Pcg32;

    #[test]
    fn segment_box_against_sampling() {
        let mut g = Pcg32::new(2);
        for _ in 0..500 {
            let p: [[f64; 3]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| g.uniform(-2.0, 2.0)));
            let half = std::array::from_fn(|_| g.uniform(0.1, 1.0));
            let brute = (0..=2000)
                .map(|i| {
                    let x = v3::add(p[0], v3::scale(v3::sub(p[1], p[0]), f64::from(i) / 2000.0));
                    v3::norm(std::array::from_fn(|i| x[i] - f64::clamp(x[i], -half[i], half[i])))
                })
                .fold(f64::MAX, f64::min);
            let d = segment_box(p[0], p[1], &half);
            assert!(d <= brute + 1e-12 && brute - d < 2e-3, "{d} {brute}");
        }
    }
}
