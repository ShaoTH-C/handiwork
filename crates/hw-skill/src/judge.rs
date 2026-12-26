//! Ground truth, for benchmarks and tests only.

use crate::manifest::{Goal, Manifest, Pred};
use hw_types::{fm, Pose};
use std::f64::consts::PI;

fn yaw(p: &Pose) -> f64 {
    let x = p.axis(0);
    fm::atan2(x[1], x[0])
}

fn off(x: f64) -> f64 {
    (x - x.round()).abs()
}

/// One 0 or 1 per goal of the manifest; `truth` has rows of id and pose.
pub fn judge(manifest_json: &str, truth: &[f64]) -> Result<Vec<f64>, String> {
    let m = Manifest::from_json(manifest_json)?;
    let body =
        |id: usize| truth.as_chunks::<8>().0.iter().find(|r| r[0] as usize == id).map(|r| Pose::from(std::array::from_fn(|i| r[1 + i])));
    m.goals.iter().map(|g| Ok(f64::from(met(&m, &m.goal(g)?, &body).unwrap_or(false)))).collect()
}

fn met(m: &Manifest, g: &Goal, body: &dyn Fn(usize) -> Option<Pose>) -> Option<bool> {
    let board = body(0)?;
    let f = &m.fixtures[g.feature];
    let part = m.parts.get(g.part)?;
    let tip = (board * f.frame).inv() * body(part.id)?;
    let depth = -tip.p[2];
    let aside = fm::hypot(tip.p[0], tip.p[1]);
    let upright = tip.axis(2)[2] > fm::cos(0.05);
    Some(match g.pred {
        Pred::Inserted => upright && aside < 2e-3 && (depth - f.seat_depth).abs() < 1e-3,
        Pred::Meshed => {
            let seated = upright && aside < 2e-3 && (depth - f.seat_depth).abs() < 1e-3;
            seated
                && f.neighbours
                    .iter()
                    .all(|n| body(n.id).is_some_and(|b| teeth_fit(&(f.frame * tip), part.teeth, &(board.inv() * b), n.teeth)))
        }
        Pred::Threaded => {
            let h = f.helix.as_ref()?;
            let turn = yaw(&tip) / (2.0 * PI);
            let off = (tip.p[2] - h.z0) / h.pitch - turn;
            // counted by the angle, the play between the flanks does not matter there
            let engaged = -(h.z0 + f.engage_depth) / h.pitch - turn - off.round();
            tip.axis(2)[2] > fm::cos(PI / 180.0) && aside < 1e-3 && engaged > 0.25 && (off - off.round()).abs() < 0.25
        }
        Pred::At => upright && tip.p[0].abs() < f.surface_half[0] && tip.p[1].abs() < f.surface_half[1] && depth.abs() < 2e-3,
    })
}

/// A tooth of one gear faces a gap of the other on the line of centres. Small modules have play for 0.15 of a pitch, and as deep as
/// the seat no tooth stands on another.
fn teeth_fit(a: &Pose, teeth_a: u32, b: &Pose, teeth_b: u32) -> bool {
    let line = fm::atan2(b.p[1] - a.p[1], b.p[0] - a.p[0]);
    let turns = |p: &Pose, line: f64, teeth: u32| (yaw(p) - line) / (2.0 * PI) * f64::from(teeth);
    off(turns(a, line, teeth_a) + turns(b, line + PI, teeth_b) + 0.5) < 0.2
}

#[cfg(test)]
mod tests {
    use super::*;

    const BENCH: &str = r#"{"board": {"pose": [0.5, 0, 0, 1, 0, 0, 0]}, "obstacles": [],
        "parts": [{"id": 1, "name": "nut", "kind": "nut", "pose": [0, 0, 0, 1, 0, 0, 0], "mass": 0.07, "com": [0, 0, 0.006],
            "inertia": [1e-5, 1e-5, 1e-5, 0, 0, 0], "height": 0.012, "outer_radius": 0.021, "grasp": []}],
        "fixtures": [{"name": "bolt", "kind": "bolt", "frame": [0.1, 0, 0.05, 1, 0, 0, 0], "seat_depth": 0.00924,
            "surface_half": [0.018, 0.018], "engage_depth": 0.00624, "helix": {"pitch": 0.003, "z0": 0.00276}}],
        "goals": [{"pred": "threaded", "part": "nut", "feature": "bolt"}]}"#;

    fn on_bolt(turns: f64, play: f64, tilt: f64) -> bool {
        let down = 0.00624 + 0.003 * turns + play;
        let nut = Pose::from_axis_angle([0.6, 0.0, 0.05 - down], [1.0, 0.0, 0.0], tilt)
            * Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], -2.0 * PI * turns);
        let rows = [(0.0, Pose { p: [0.5, 0.0, 0.0], ..Pose::IDENTITY }), (1.0, nut)];
        let truth: Vec<f64> = rows.iter().flat_map(|(id, p)| [*id].into_iter().chain(p.to_array())).collect();
        judge(BENCH, &truth).unwrap() == [1.0]
    }

    #[test]
    fn a_nut_counts_from_a_quarter_turn_on() {
        for play in [-1.5e-4, 0.0, 1.5e-4] {
            assert!(on_bolt(0.26, play, 0.0) && on_bolt(2.0, play, 0.0));
            assert!(!on_bolt(0.24, play, 0.0) && !on_bolt(-0.5, play, 0.0));
        }
        assert!(!on_bolt(1.0, 0.0, 0.02), "leans");
        assert!(!on_bolt(1.0, 1.2e-3, 0.0), "not on the thread");
    }

    #[test]
    fn a_manifest_that_can_not_be_read_is_an_error() {
        assert!(judge("{}", &[]).unwrap_err().contains("manifest"));
        assert!(judge(&BENCH.replace("\"part\": \"nut\"", "\"part\": \"cap\""), &[]).unwrap_err().contains("cap"));
        assert!(judge(&BENCH.replace("threaded", "pressed"), &[]).unwrap_err().contains("pressed"));
    }

    #[test]
    fn teeth_count_on_the_true_line_of_centres() {
        let (pitch, apart) = (2.0 * PI / 20.0, 0.04064);
        let gear = |x: f64, y: f64, a: f64| Pose::from_axis_angle([x, y, 0.0], [0.0, 0.0, 1.0], a);
        let other = gear(apart, 0.0, 0.3 * pitch);
        for aside in [-5e-4, 0.0, 5e-4] {
            let line = fm::atan2(-aside, apart);
            let facing = PI + 2.0 * line - 0.3 * pitch + 0.5 * pitch;
            for (off, fits) in [(0.0, true), (0.15, true), (-0.15, true), (0.25, false), (0.5, false)] {
                assert_eq!(teeth_fit(&gear(0.0, aside, facing + off * pitch), 20, &other, 20), fits, "{aside} {off}");
            }
        }
    }
}
