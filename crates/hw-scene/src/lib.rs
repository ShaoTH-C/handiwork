//! Scenes for the bench: parts and fixtures as exact convex pieces, spliced into the arm model.

mod fixture;
mod gear;
mod mjcf;
mod near;
mod part;
mod solid;
mod spec;
mod thread;

use hw_types::Pose;
use mjcf::Text;
use serde_json::{json, Value};
use solid::{Moments, Solid, Touch};
use spec::Spec;

pub struct SceneOut {
    pub mjcf: String,
    pub manifest_json: String,
}

const BOARD_MASS: f64 = 8.0;

/// A table without an arm, for `build`.
pub const PLAIN: &str = include_str!("plain.xml");

/// Later keys win.
fn merged<const K: usize>(v: [Value; K]) -> Value {
    Value::Object(v.into_iter().flat_map(|x| x.as_object().cloned().unwrap_or_default()).collect())
}

fn weight(m: &Moments) -> Value {
    json!({ "mass": m.m, "com": m.com(), "inertia": m.inertia() })
}

/// `world` is a robot model or `PLAIN`, the scene goes into its markers. A keyframe comes along where all joints are known.
pub fn build(spec_json: &str, world: &str) -> Result<SceneOut, String> {
    let spec: Spec = serde_json::from_str(spec_json).map_err(|e| format!("scene spec: {e}"))?;
    spec.check().map_err(|e| format!("scene spec: {e}"))?;
    let fitted = spec.fixtures.iter().map(|f| fixture::make(f, spec.board.size[2], &spec)).collect::<Result<Vec<_>, _>>()?;
    let made = spec.parts.iter().map(|p| part::make(p, &spec)).collect::<Result<Vec<_>, _>>()?;

    let [lx, ly, top] = spec.board.size;
    let half = [0.5 * lx, 0.5 * ly];
    let mut plate = Solid::default();
    plate.cuboid([0.0; 2], half, [0.0, top], Touch::Ground, "anodised");
    let load = fitted.iter().fold(Moments::default(), |m, f| m.plus(f.solid.mass));
    if load.m > 0.8 * BOARD_MASS {
        return Err(format!("{:.1} kg of fixtures on a board of {BOARD_MASS} kg", load.m));
    }
    let corners = [[half[0], half[1]], [-half[0], half[1]], [-half[0], -half[1]], [half[0], -half[1]]];
    plate.mass = Moments::prism(&corners, [0.0, top], (BOARD_MASS - load.m) / (lx * ly * top)).plus(load);

    let mut text = Text::default();
    let panda = world.contains("\"joint1\"");
    let mut qpos = if panda { [&spec.home[..], &[0.04; 2]].concat() } else { Vec::new() };
    qpos.extend(spec.board.pose.to_array());
    let mut bodies = vec![json!({ "id": 0, "name": "board", "body": "board" })];
    let mut obstacles = vec![[[0.0, 0.0, 0.5 * top], [half[0], half[1], 0.5 * top]]];
    let (mut parts, mut fixtures) = (Vec::new(), Vec::new());

    for (i, (p, m)) in spec.parts.iter().zip(&made).enumerate() {
        let who = json!({ "id": i + 1, "name": p.name, "body": format!("part_{}", p.name) });
        let tip = json!({ "tip": Pose::IDENTITY });
        parts.push(merged([json!(p), m.facts.clone(), weight(&m.solid.mass), who.clone(), tip]));
        bodies.push(who);
    }

    text.open("board", &spec.board.pose, "<freejoint name=\"board_j\"/>", &plate);
    text.geoms("board", &plate);
    for (i, (f, fit)) in spec.fixtures.iter().zip(&fitted).enumerate() {
        let name = format!("fix_{}", f.name);
        text.geoms(&name, &fit.solid);
        text.site(&format!("feat_{}", f.name), &fit.frame);
        obstacles.extend(&fit.boxes);
        let mut near = Vec::new();
        for m in &fit.moving {
            let body = format!("{name}_{}", m.name);
            text.open(&body, &m.pose, &format!("<joint name=\"{body}_j\" {}/>", m.joint), &m.solid);
            text.geoms(&body, &m.solid);
            text.close();
            let who = json!({ "id": bodies.len(), "name": m.name, "body": body });
            near.push(merged([m.facts.clone(), who.clone(), json!({ "at": [m.pose.p[0], m.pose.p[1]] })]));
            bodies.push(who);
            qpos.push(0.0);
        }
        let place = json!({ "id": i, "body": "board", "frame": fit.frame, "neighbours": near });
        fixtures.push(merged([json!(f), fit.facts.clone(), place]));
    }
    text.close();
    for (p, m) in spec.parts.iter().zip(&made) {
        let name = format!("part_{}", p.name);
        text.open(&name, &p.pose, &format!("<freejoint name=\"{name}_j\"/>"), &m.solid);
        text.geoms(&name, &m.solid);
        text.close();
        qpos.extend(p.pose.to_array());
    }

    let manifest = json!({
        "seed": spec.seed,
        "home": spec.home,
        "board": merged([json!(spec.board), json!({ "id": 0, "body": "board" }), weight(&plate.mass)]),
        "bodies": bodies,
        "parts": parts,
        "fixtures": fixtures,
        "obstacles": obstacles
            .iter()
            .map(|[c, h]| json!({ "frame": "board", "pose": Pose::new(*c, [1.0, 0.0, 0.0, 0.0]), "half": h }))
            .collect::<Vec<_>>(),
        "goals": spec.goals.clone().unwrap_or_else(|| near::pairs(&spec)),
    });
    let home = (panda || !world.contains("joint")).then_some(&qpos[..]);
    Ok(SceneOut { mjcf: mjcf::splice(world, &text, spec.friction, home)?, manifest_json: manifest.to_string() })
}
