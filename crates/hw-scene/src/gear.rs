use crate::solid::{polar, polygon, prism, Moments, Shape, Solid, Touch, P2, STAVES};
use hw_types::{fm, Pose};
use std::f64::consts::PI;

const ALPHA: f64 = 20.0 * PI / 180.0;
const FLANK: usize = 5;
pub const HUB: [f64; 2] = [0.010, 0.014];

/// Involute spur gear, 20 degrees, no profile shift, dedendum 1.25 m. Tooth 0 is centred on +x.
#[derive(Clone, Copy)]
pub struct Spur {
    pub module: f64,
    pub teeth: u32,
}

fn inv(a: f64) -> f64 {
    fm::tan(a) - a
}

impl Spur {
    pub fn pitch_r(&self) -> f64 {
        0.5 * self.module * f64::from(self.teeth)
    }

    pub fn tip_r(&self) -> f64 {
        self.pitch_r() + self.module
    }

    pub fn root_r(&self) -> f64 {
        self.pitch_r() - 1.25 * self.module
    }

    fn base_r(&self) -> f64 {
        self.pitch_r() * fm::cos(ALPHA)
    }

    /// Half of the tooth as seen from the axis, on the involute at t = tan(pressure angle).
    fn half_angle(&self, t: f64) -> f64 {
        0.5 * PI / f64::from(self.teeth) + inv(ALPHA) - (t - fm::atan(t))
    }

    /// Where the involute has this radius; it begins at the base circle.
    fn reach(&self, r: f64) -> f64 {
        let q = r / self.base_r();
        (q * q - 1.0).max(0.0).sqrt()
    }

    pub fn tooth(&self) -> Vec<P2> {
        let (t0, t1) = (self.reach(self.root_r()), self.reach(self.tip_r()));
        let mut flank = vec![(self.root_r(), self.half_angle(t0))];
        for i in usize::from(t0 > 0.0)..FLANK {
            let t = t0 + (t1 - t0) * i as f64 / (FLANK - 1) as f64;
            flank.push((self.base_r() * (1.0 + t * t).sqrt(), self.half_angle(t)));
        }
        let low = flank.iter().map(|&(r, a)| polar(r, -a));
        low.chain(flank.iter().rev().map(|&(r, a)| polar(r, a))).collect()
    }

    /// The body between the teeth, its edges are the feet of the teeth.
    pub fn body(&self) -> Vec<P2> {
        let a = self.half_angle(self.reach(self.root_r()));
        let step = 2.0 * PI / f64::from(self.teeth);
        (0..self.teeth)
            .flat_map(|k| [polar(self.root_r(), step * f64::from(k) - a), polar(self.root_r(), step * f64::from(k) + a)])
            .collect()
    }

    /// Centre distance at which two gears of standard thickness have this play at the pitch circle.
    pub fn distance(&self, other: &Spur, backlash: f64) -> f64 {
        let a0 = self.pitch_r() + other.pitch_r();
        let play = |a: f64| 2.0 * a * (inv(fm::acos(a0 * fm::cos(ALPHA) / a)) - inv(ALPHA));
        let (mut lo, mut hi) = (a0, a0 + 2.0 * self.module);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if play(mid) < backlash {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    fn put_teeth(&self, s: &mut Solid, width: f64, look: &'static str, density: f64) {
        let t = self.tooth();
        let m = s.mesh(prism(&t, &t, [0.0, width]));
        for k in 0..self.teeth {
            let a = 2.0 * PI * f64::from(k) / f64::from(self.teeth);
            s.add(Shape::Mesh(m), Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], a), Touch::Mate, look);
            let (sn, cs) = fm::sin_cos(a);
            let turned: Vec<P2> = t.iter().map(|p| [cs * p[0] - sn * p[1], sn * p[0] + cs * p[1]]).collect();
            s.mass = s.mass.plus(Moments::prism(&turned, [0.0, width], density));
        }
    }

    pub fn part(&self, width: f64, bore: f64, look: &'static str, density: f64) -> Solid {
        let mut s = Solid::default();
        let (body, hub) = (self.body(), polygon(STAVES, HUB[0], 0.0));
        let top = width + HUB[1];
        // hub all the way down, so that only one ring of staves is near the shaft
        s.ring(Pose::IDENTITY, bore, &hub, [0.0, top], Touch::Mate, look);
        s.ring(Pose::IDENTITY, HUB[0], &body, [0.0, width], Touch::Mate, look);
        s.mass = Moments::prism(&body, [0.0, width], density).plus(Moments::prism(&hub, [width, top], density)).minus(Moments::cylinder(
            bore,
            [0.0, top],
            density,
        ));
        self.put_teeth(&mut s, width, look, density);
        s.cylinder([0.0; 2], self.tip_r(), [0.0, width], Touch::Hull, "");
        s.cylinder([0.0; 2], HUB[0], [width, top], Touch::Hull, "");
        s
    }

    pub fn idler(&self, width: f64, look: &'static str, density: f64) -> Solid {
        let mut s = Solid::default();
        let body = self.body();
        s.hull(prism(&body, &body, [0.0, width]), Pose::IDENTITY, Touch::Mate, look);
        s.mass = Moments::prism(&body, [0.0, width], density);
        self.put_teeth(&mut s, width, look, density);
        s.cylinder([0.0; 2], self.tip_r(), [0.0, width], Touch::Guard, "");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Spur = Spur { module: 0.002, teeth: 20 };

    #[test]
    fn tooth_is_convex_and_half_a_pitch_wide() {
        // from 42 teeth on the root lies outside the base circle
        for g in [G, Spur { module: 0.001, teeth: 80 }] {
            let t = g.tooth();
            for i in 0..t.len() {
                let (a, b, c) = (t[i], t[(i + 1) % t.len()], t[(i + 2) % t.len()]);
                assert!((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > 0.0, "corner {i}");
                let r = (a[0] * a[0] + a[1] * a[1]).sqrt();
                assert!((fm::atan2(a[1], a[0]).abs() - g.half_angle(g.reach(r))).abs() < 1e-7, "corner {i}");
            }
            let w = 2.0 * g.half_angle(fm::tan(ALPHA)) * g.pitch_r();
            assert!((w - 0.5 * PI * g.module).abs() < 1e-12);
        }
    }

    #[test]
    fn distance_gives_the_backlash() {
        assert!((G.distance(&G, 0.0) - 0.040).abs() < 1e-9);
        let a = G.distance(&G, 0.0005);
        // first order: 2 da tan(alpha)
        assert!((a - 0.040 - 0.0005 / (2.0 * fm::tan(ALPHA))).abs() < 5e-5, "{a}");
    }
}
