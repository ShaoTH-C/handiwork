use crate::solid::{Shape, Solid, Touch};
use hw_types::{fm, v3::V3, Pose};
use std::f64::consts::PI;

const TURN: f64 = 2.0 * PI;
const STEP: f64 = TURN / 24.0;
/// Steps per wedge of the bolt, an outside ridge stays convex over 45 degrees.
const SPAN: usize = 3;
/// Thickness of the ridge at its very start, full after `SPAN` steps. A taper in radius would wedge two starts that meet.
const START: f64 = 0.05;
const TAN30: f64 = 0.577_350_269_189_625_8;

/// ISO metric profile, right hand.
#[derive(Clone, Copy)]
pub struct Thread {
    pub d: f64,
    pub p: f64,
}

/// Four corners of the ridge at angle `a`: inner radius and half thickness, outer radius and half thickness.
fn section(a: f64, z: f64, inner: [f64; 2], outer: [f64; 2]) -> Vec<V3> {
    let (s, c) = fm::sin_cos(a);
    [inner, outer].iter().flat_map(|&[r, h]| [[r * c, r * s, z - h], [r * c, r * s, z + h]]).collect()
}

impl Thread {
    fn pitch_r(&self) -> f64 {
        0.5 * self.d - 0.324_760 * self.p
    }

    pub fn minor_r(&self) -> f64 {
        0.5 * self.d - 0.541_266 * self.p
    }

    pub fn root_r(&self) -> f64 {
        0.5 * self.d - 0.613_435 * self.p
    }

    pub fn mouth_r(&self) -> f64 {
        0.5 * self.d + 0.12 * self.p
    }

    fn half(&self, r: f64, side: f64) -> f64 {
        0.25 * self.p + side * (r - self.pitch_r()) * TAN30
    }

    fn rise(&self, a: f64) -> f64 {
        self.p * a / TURN
    }

    /// Height of the first full section below the end of the thread.
    pub fn bolt_start(&self) -> f64 {
        self.half(self.root_r(), -1.0)
    }

    pub fn nut_start(&self, clearance: f64) -> f64 {
        self.half(self.mouth_r() + 0.0002, 1.0) - clearance
    }

    /// Ridge that ends full size at angle 0 and height `z`, with a tapered start above it; `turns` down with contact, then `more` without.
    pub fn outside(&self, s: &mut Solid, z: f64, turns: usize, more: usize, look: &'static str) {
        let (root, crest) = (self.root_r(), 0.5 * self.d);
        let cut = |a: f64, k: f64| {
            let r0 = root - 0.0004;
            section(a, self.rise(a), [r0, k * self.half(r0, -1.0)], [crest, k * self.half(crest, -1.0)])
        };
        let wedge = (0..=SPAN).flat_map(|j| cut(-STEP * j as f64, 1.0)).collect();
        let start = (0..=SPAN).flat_map(|j| cut(STEP * j as f64, 1.0 - (1.0 - START) * j as f64 / SPAN as f64)).collect();
        s.hull(start, Pose::new([0.0, 0.0, z], [1.0, 0.0, 0.0, 0.0]), Touch::Ridge, look);
        let m = s.mesh(wedge);
        let per_turn = 24 / SPAN;
        for k in 0..turns * per_turn + more {
            let a = -STEP * (SPAN * k) as f64;
            let touch = if k < turns * per_turn { Touch::Ridge } else { Touch::Show };
            s.add(Shape::Mesh(m), Pose::from_axis_angle([0.0, 0.0, z + self.rise(a)], [0.0, 0.0, 1.0], a), touch, look);
        }
    }

    /// Ridge of a nut from angle 0 and height `z` up to `top`. The first and the last turn carry.
    pub fn inside(&self, s: &mut Solid, z: f64, top: f64, clearance: f64, look: &'static str) {
        let (crest, back) = (self.minor_r(), self.mouth_r() + 0.0002);
        let out = 1.0 / fm::cos(0.5 * STEP);
        let cut = |a: f64, k: f64| {
            let half = |r: f64| k * (self.half(r, 1.0) - clearance);
            section(a, self.rise(a), [crest * out, half(crest)], [back * out, half(back)])
        };
        for j in 0..SPAN {
            let k = |j: usize| 1.0 - (1.0 - START) * j as f64 / SPAN as f64;
            let v = [cut(-STEP * j as f64, k(j)), cut(-STEP * (j + 1) as f64, k(j + 1))].concat();
            s.hull(v, Pose::new([0.0, 0.0, z], [1.0, 0.0, 0.0, 0.0]), Touch::Ridge, look);
        }
        let m = s.mesh([cut(0.0, 1.0), cut(STEP, 1.0)].concat());
        let n = ((top - z) / self.rise(STEP)).floor() as usize;
        for k in 0..n {
            let a = STEP * k as f64;
            let touch = if k < 24 || k + 24 >= n { Touch::Ridge } else { Touch::Show };
            s.add(Shape::Mesh(m), Pose::from_axis_angle([0.0, 0.0, z + self.rise(a)], [0.0, 0.0, 1.0], a), touch, look);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flanks_leave_the_clearance() {
        let t = Thread { d: 0.024, p: 0.003 };
        let c = 0.00015;
        for r in [0.0106, 0.0112, 0.0118] {
            let gap = 0.5 * t.p - t.half(r, -1.0) - (t.half(r, 1.0) - c);
            assert!((gap - c).abs() < 1e-12);
        }
        assert!((t.half(0.5 * t.d, -1.0) - t.p / 16.0).abs() < 1e-8);
    }
}
