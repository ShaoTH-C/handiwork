//! The coarse camera: true poses in, late and shifted poses out.

use crate::manifest::Manifest;
use hw_types::{v3, Pcg32, Pose};

/// Camera ids of features start here, parts keep theirs.
pub const FEATURE_ID: usize = 100;
const REDRAW: f64 = 5e-3;
const JITTER: f64 = 0.1e-3;
const YAW: f64 = 0.035;

struct Object {
    id: usize,
    row: usize,
    at: Pose,
    dz: f64,
    shift: [f64; 3],
    yaw: f64,
    drawn_at: Option<[f64; 3]>,
    before: Option<Pose>,
}

pub struct Camera {
    band: f64,
    rng: Pcg32,
    objects: Vec<Object>,
}

impl Camera {
    /// An unreadable manifest gives a camera that sees nothing; `Engine::new` reports it.
    pub fn new(manifest_json: &str, error_band: f64, seed: u64) -> Camera {
        let object = |id, row, at, dz| Object { id, row, at, dz, shift: [0.0; 3], yaw: 0.0, drawn_at: None, before: None };
        let objects = Manifest::from_json(manifest_json).map_or(vec![], |m| {
            let parts = m.parts.iter().map(|p| object(p.id, p.id, Pose::IDENTITY, 2e-3));
            let features = m.fixtures.iter().enumerate().map(|(i, f)| object(FEATURE_ID + i, 0, f.frame, 1e-3));
            parts.chain(features).collect()
        });
        Camera { band: error_band, rng: Pcg32::new(seed ^ 0xca3e_0a5e), objects }
    }

    pub fn relook(&mut self) {
        for o in &mut self.objects {
            o.drawn_at = None;
        }
    }

    /// Called at 5 Hz with rows of id and pose; returns the same, 100 ms old.
    pub fn observe(&mut self, truth: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(8 * self.objects.len());
        for o in &mut self.objects {
            let Some(row) = truth.as_chunks::<8>().0.iter().find(|r| r[0] as usize == o.row) else { continue };
            let now = Pose::from(std::array::from_fn(|i| row[1 + i])) * o.at;
            let old = o.before.replace(now).map_or(now, |b| b.lerp(&now, 0.5));
            if o.drawn_at.is_none_or(|p| v3::norm(v3::sub(p, old.p)) > REDRAW) {
                let g = &mut self.rng;
                o.shift = [g.uniform(-self.band, self.band), g.uniform(-self.band, self.band), g.uniform(-o.dz, o.dz)];
                o.yaw = g.uniform(-YAW, YAW);
                o.drawn_at = Some(old.p);
            }
            let jitter = std::array::from_fn(|_| JITTER * self.rng.normal());
            let turned = Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], o.yaw) * Pose { p: [0.0; 3], q: old.q };
            let seen = Pose { p: v3::add(v3::add(old.p, o.shift), jitter), q: turned.q };
            out.push(o.id as f64);
            out.extend(seen.to_array());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BAND: f64 = 5e-3;
    const PEG: &str = r#"{"obstacles": [], "fixtures": [], "parts": [{"id": 1, "name": "peg", "kind": "peg", "mass": 0.1,
        "com": [0, 0, 0.03], "inertia": [1e-5, 1e-5, 1e-5, 0, 0, 0], "height": 0.06, "outer_radius": 0.008, "grasp": []}]}"#;

    fn look(c: &mut Camera, p: [f64; 3]) -> [f64; 3] {
        let row = c.observe(&[1.0, p[0], p[1], p[2], 1.0, 0.0, 0.0, 0.0]);
        [row[1] - p[0], row[2] - p[1], row[3] - p[2]]
    }

    fn apart(a: [f64; 3], b: [f64; 3]) -> f64 {
        v3::norm(v3::sub(a, b))
    }

    #[test]
    fn the_error_stays_until_the_part_moves_or_a_new_look() {
        let mut far = 0.0f64;
        for seed in 0..200 {
            let mut c = Camera::new(PEG, BAND, seed);
            let first = look(&mut c, [0.4, 0.1, 0.0]);
            far = first[..2].iter().fold(far, |m, x| m.max(x.abs()));
            assert!(first[..2].iter().all(|x| x.abs() < BAND + 6.0 * JITTER) && first[2].abs() < 2e-3 + 6.0 * JITTER);
            for _ in 0..5 {
                assert!(apart(look(&mut c, [0.4, 0.1, 0.0]), first) < 12.0 * JITTER);
            }
            c.relook();
            let second = look(&mut c, [0.4, 0.1, 0.0]);
            look(&mut c, [0.42, 0.1, 0.0]);
            let third = look(&mut c, [0.42, 0.1, 0.0]);
            assert!(apart(first, second) > 1e-5 && apart(second, third) > 1e-5);
        }
        assert!(far > 0.95 * BAND);
    }

    #[test]
    fn a_frame_is_half_a_period_old() {
        let mut c = Camera::new(PEG, 0.0, 1);
        look(&mut c, [0.4, 0.1, 0.0]);
        let late = look(&mut c, [0.404, 0.1, 0.0]);
        assert!((late[0] + 2e-3).abs() < 6.0 * JITTER, "{late:?}");
    }
}
