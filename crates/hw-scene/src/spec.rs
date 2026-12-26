use hw_types::Pose;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "home")]
    pub home: [f64; 7],
    /// between parts and fixtures
    #[serde(default = "friction")]
    pub friction: f64,
    #[serde(default)]
    pub board: Board,
    #[serde(default)]
    pub fixtures: Vec<Fixture>,
    #[serde(default)]
    pub parts: Vec<Part>,
    pub goals: Option<Vec<Goal>>,
}

fn friction() -> f64 {
    0.3
}

#[allow(clippy::approx_constant)]
fn home() -> [f64; 7] {
    [0.0, -0.311015, 0.0, -2.347423, 0.0, 2.036408, 0.785398]
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Board {
    pub pose: Pose,
    pub size: [f64; 3],
}

impl Default for Board {
    fn default() -> Board {
        Board { pose: Pose::new([0.52, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]), size: [0.32, 0.24, 0.010] }
    }
}

type Keys = Map<String, Value>;

fn take<T: DeserializeOwned>(m: &mut Keys, who: &str, key: &str) -> Result<T, String> {
    let v = m.remove(key).ok_or_else(|| format!("{who} needs `{key}`"))?;
    serde_json::from_value(v).map_err(|e| format!("{who}: {key}: {e}"))
}

// serde can not refuse unknown keys next to a flattened field
fn rest<T: DeserializeOwned>(m: Keys, who: &str) -> Result<T, String> {
    serde_json::from_value(Value::Object(m)).map_err(|e| format!("{who}: {e}"))
}

impl TryFrom<Keys> for Fixture {
    type Error = String;
    fn try_from(mut m: Keys) -> Result<Fixture, String> {
        let name: String = take(&mut m, "a fixture", "name")?;
        Ok(Fixture { at: take(&mut m, &name, "at")?, kind: rest(m, &name)?, name })
    }
}

impl TryFrom<Keys> for Part {
    type Error = String;
    fn try_from(mut m: Keys) -> Result<Part, String> {
        let name: String = take(&mut m, "a part", "name")?;
        Ok(Part { pose: take(&mut m, &name, "pose")?, kind: rest(m, &name)?, name })
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "Keys")]
pub struct Fixture {
    pub name: String,
    pub at: [f64; 2],
    #[serde(flatten)]
    pub kind: Feature,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Feature {
    Hole(Hole),
    Shaft(Shaft),
    Bolt(Bolt),
    Button(Button),
    Surface(Surface),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hole {
    /// of the peg it is made for
    pub radius: f64,
    pub clearance: f64,
    pub depth: f64,
    #[serde(default)]
    pub chamfer: f64,
    #[serde(default = "block")]
    pub block: f64,
}

fn block() -> f64 {
    0.07
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shaft {
    pub radius: f64,
    pub height: f64,
    #[serde(default)]
    pub neighbours: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bolt {
    pub d: f64,
    pub pitch: f64,
    pub length: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Button {
    pub travel: f64,
    pub force: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    pub size: [f64; 2],
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "Keys")]
pub struct Part {
    pub name: String,
    pub pose: Pose,
    #[serde(flatten)]
    pub kind: Piece,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Piece {
    Peg(Peg),
    Gear(Gear),
    Nut(Nut),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peg {
    pub radius: f64,
    pub length: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gear {
    pub module: f64,
    pub teeth: u32,
    pub width: f64,
    pub bore_clearance: f64,
    pub backlash: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Nut {
    pub d: f64,
    pub pitch: f64,
    pub flank_clearance: f64,
    pub height: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Goal {
    pub pred: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
}

/// Lengths are metres; a clearance, a chamfer or a backlash may be zero.
fn sizes(name: &str, thing: Value) -> Result<(), String> {
    for (k, v) in thing.as_object().into_iter().flatten() {
        let Some(x) = v.as_f64().filter(|_| !matches!(k.as_str(), "teeth" | "force")) else { continue };
        let gap = k.ends_with("clearance") || k == "chamfer" || k == "backlash";
        if !(if gap { (0.0..0.01).contains(&x) } else { x > 0.0 && x < 0.5 }) {
            return Err(format!("{name}: {k} = {x} is not a length in metres that fits on the board"));
        }
    }
    Ok(())
}

impl Spec {
    pub fn check(&self) -> Result<(), String> {
        if !(0.01..=1.0).contains(&self.friction) {
            return Err(format!("friction = {}: expected a coefficient between 0.01 and 1", self.friction));
        }
        let mut names: Vec<&str> = Vec::new();
        let things = self.fixtures.iter().map(|f| (&f.name, json!(f))).chain(self.parts.iter().map(|p| (&p.name, json!(p))));
        for (name, thing) in things {
            if names.contains(&name.as_str()) {
                return Err(format!("two things are called `{name}`"));
            }
            names.push(name);
            sizes(name, thing)?;
        }
        for g in self.goals.iter().flatten() {
            if !["inserted", "meshed", "threaded", "at"].contains(&g.pred.as_str()) {
                return Err(format!("goal `{}`: expected inserted, meshed, threaded or at", g.pred));
            }
            if let Some(p) = g.part.as_ref().filter(|p| !self.parts.iter().any(|x| x.name == **p)) {
                return Err(format!("goal `{}`: there is no part `{p}`", g.pred));
            }
            if let Some(f) = g.feature.as_ref().filter(|f| !self.fixtures.iter().any(|x| x.name == **f)) {
                return Err(format!("goal `{}`: there is no fixture `{f}`", g.pred));
            }
        }
        Ok(())
    }
}
