use crate::{
    gear::{Spur, HUB},
    near,
    solid::{polygon, prism, Moments, Solid, Touch, BRASS, STEEL},
    spec::{Feature, Part, Piece, Spec},
    thread::Thread,
};
use hw_types::Pose;
use serde_json::{json, Value};
use std::f64::consts::PI;

/// Lowest point of a finger below the tool point.
const FINGER: f64 = 0.009;

/// `solid` in the part frame: tip face at z = 0, z away from the mating direction.
pub struct Made {
    pub solid: Solid,
    pub facts: Value,
}

pub fn make(p: &Part, spec: &Spec) -> Result<Made, String> {
    match &p.kind {
        Piece::Peg(k) => {
            let mut s = Solid::default();
            s.cylinder([0.0; 2], k.radius, [0.0, k.length], Touch::Solid, "steel");
            s.mass = Moments::cylinder(k.radius, [0.0, k.length], STEEL);
            Ok(Made {
                facts: json!({
                    "height": k.length, "outer_radius": k.radius, "disc_radius": k.radius,
                    "grasp": grasps(k.length - 0.010, 2.0 * k.radius, 8, &[0.0, 0.25 * PI, -0.25 * PI]),
                }),
                solid: s,
            })
        }
        Piece::Gear(g) => {
            let shaft = near::feature(spec, &p.name, "shaft").and_then(|n| spec.fixtures.iter().find(|f| f.name == n));
            let bore = match shaft.map(|f| &f.kind) {
                Some(Feature::Shaft(s)) => s.radius + g.bore_clearance,
                _ => return Err(format!("{}: a gear needs a shaft on the board", p.name)),
            };
            if bore > HUB[0] - 1e-3 || g.teeth < 12 {
                return Err(format!("{}: at least 12 teeth and a bore below {} mm", p.name, 2e3 * HUB[0] - 2.0));
            }
            let spur = Spur { module: g.module, teeth: g.teeth };
            Ok(Made {
                solid: spur.part(g.width, bore, "brass", BRASS),
                facts: json!({
                    "height": g.width + HUB[1], "outer_radius": spur.tip_r(), "opening_radius": bore, "tooth_phase": 0.0,
                    "grasp": grasps(g.width + FINGER + 0.0015, 2.0 * HUB[0], 8, &[0.0]),
                }),
            })
        }
        Piece::Nut(n) => {
            let t = Thread { d: n.d, p: n.pitch };
            let (af, z) = (1.5 * n.d, t.nut_start(n.flank_clearance));
            let hex = polygon(6, 0.5 * af, 0.0);
            let mut s = Solid::default();
            s.ring(Pose::IDENTITY, t.mouth_r(), &hex, [0.0, n.height], Touch::Ring, "black_oxide");
            t.inside(&mut s, z, n.height - z, n.flank_clearance, "black_oxide");
            s.hull(prism(&hex, &hex, [0.0, n.height]), Pose::IDENTITY, Touch::Hull, "");
            s.mass = Moments::prism(&hex, [0.0, n.height], STEEL).minus(Moments::cylinder(0.46 * n.d, [0.0, n.height], STEEL));
            Ok(Made {
                facts: json!({
                    "height": n.height, "outer_radius": af / 3f64.sqrt(), "opening_radius": t.mouth_r(), "minor_radius": t.minor_r(),
                    "grasp": grasps(FINGER + 0.0015, af, 6, &[0.0, 0.25 * PI, -0.25 * PI]),
                }),
                solid: s,
            })
        }
    }
}

/// Tool poses in the part frame, the hand above the part and inclined about its closing axis.
fn grasps(z: f64, opening: f64, turns: usize, inclines: &[f64]) -> Value {
    let turn = |axis, a| Pose::from_axis_angle([0.0; 3], axis, a);
    let mut all = Vec::new();
    for &b in inclines {
        for k in 0..turns {
            let a = 2.0 * PI * k as f64 / turns as f64;
            let mut t = turn([0.0, 0.0, 1.0], a) * turn([1.0, 0.0, 0.0], PI) * turn([0.0, 1.0, 0.0], b);
            t.p[2] = z;
            all.push(json!({ "pose": t, "opening": opening, "incline": b }));
        }
    }
    Value::Array(all)
}
