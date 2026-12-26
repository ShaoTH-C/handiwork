//! What the scene tells the engine, the camera and the judge.

use hw_types::Pose;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartKind {
    Peg,
    Gear,
    Nut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FeatureKind {
    Hole,
    Shaft,
    Bolt,
    Button,
    Surface,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Grasp {
    /// T in the part frame
    pub pose: Pose,
    pub opening: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Part {
    pub id: usize,
    pub name: String,
    pub kind: PartKind,
    pub mass: f64,
    pub com: [f64; 3],
    pub inertia: [f64; 6],
    pub height: f64,
    pub outer_radius: f64,
    #[serde(default)]
    pub disc_radius: f64,
    #[serde(default)]
    pub opening_radius: f64,
    pub grasp: Vec<Grasp>,
    #[serde(default)]
    pub teeth: u32,
    #[serde(default)]
    pub width: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Helix {
    pub pitch: f64,
    /// height of the nut's tip in C at yaw 0, modulo the pitch
    pub z0: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Feature {
    pub name: String,
    pub kind: FeatureKind,
    /// C in the board frame
    pub frame: Pose,
    pub seat_depth: f64,
    #[serde(default)]
    pub disc_radius: f64,
    #[serde(default)]
    pub opening_radius: f64,
    /// width of a bevel, around a hole on top of its opening
    #[serde(default)]
    pub chamfer: f64,
    pub surface_half: [f64; 2],
    #[serde(default)]
    pub neighbours: Vec<Moving>,
    #[serde(default)]
    pub engage_depth: f64,
    pub helix: Option<Helix>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Moving {
    pub id: usize,
    #[serde(default)]
    pub teeth: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Obstacle {
    pub pose: Pose,
    pub half: [f64; 3],
}

/// The poses of board and parts in it are the truth, so they are not even read.
#[derive(Clone, Debug, Deserialize)]
pub struct Manifest {
    pub parts: Vec<Part>,
    pub fixtures: Vec<Feature>,
    pub obstacles: Vec<Obstacle>,
    #[serde(default)]
    pub goals: Vec<GoalSpec>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pred {
    Inserted,
    Meshed,
    Threaded,
    At,
}

#[derive(Clone, Debug, Deserialize)]
pub struct GoalSpec {
    pub pred: Pred,
    pub part: Option<String>,
    pub feature: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Options {
    pub search: Option<String>,
    pub camera_error: Option<f64>,
    pub ft_noise: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Job {
    pub goals: Vec<GoalSpec>,
    #[serde(default)]
    pub options: Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Goal {
    pub pred: Pred,
    pub part: usize,
    pub feature: usize,
}

impl Manifest {
    pub fn from_json(s: &str) -> Result<Manifest, String> {
        serde_json::from_str(s).map_err(|e| format!("manifest: {e}"))
    }

    pub fn goal(&self, g: &GoalSpec) -> Result<Goal, String> {
        let find = |name: &Option<String>, all: Vec<&String>, what: &str| {
            let Some(name) = name else { return Err(format!("goal {:?} names no {what}", g.pred)) };
            all.iter().position(|n| *n == name).ok_or(format!("no {what} called {name}"))
        };
        let p = find(&g.part, self.parts.iter().map(|p| &p.name).collect(), "part")?;
        let f = find(&g.feature, self.fixtures.iter().map(|f| &f.name).collect(), "feature")?;
        let fits = match g.pred {
            Pred::Inserted => (Some(PartKind::Peg), FeatureKind::Hole),
            Pred::Meshed => (Some(PartKind::Gear), FeatureKind::Shaft),
            Pred::Threaded => (Some(PartKind::Nut), FeatureKind::Bolt),
            Pred::At => (None, FeatureKind::Surface),
        };
        if fits.0.is_some_and(|k| self.parts[p].kind != k) || self.fixtures[f].kind != fits.1 {
            return Err(format!("{} does not go with {}", g.part.as_deref().unwrap_or("this goal"), self.fixtures[f].name));
        }
        Ok(Goal { pred: g.pred, part: p, feature: f })
    }

    pub fn goals(&self, all: &[GoalSpec]) -> Result<Vec<Goal>, String> {
        all.iter().map(|g| self.goal(g)).collect()
    }
}
