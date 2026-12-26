use crate::spec::{Feature, Goal, Piece, Spec};

fn kind(f: &Feature) -> &'static str {
    match f {
        Feature::Hole(_) => "hole",
        Feature::Shaft(_) => "shaft",
        Feature::Bolt(_) => "bolt",
        Feature::Button(_) => "button",
        Feature::Surface(_) => "surface",
    }
}

/// The feature a part is made for: what the goals say, else the first of its kind that fits and is not taken.
pub fn feature<'a>(spec: &'a Spec, part: &str, wanted: &str) -> Option<&'a str> {
    let goals = spec.goals.as_deref().unwrap_or_default();
    let named = goals.iter().find(|g| g.part.as_deref() == Some(part)).and_then(|g| g.feature.as_deref());
    let of_kind = |n: &&str| spec.fixtures.iter().any(|f| f.name == **n && kind(&f.kind) == wanted);
    named.filter(of_kind).or_else(|| {
        pairs(spec)
            .iter()
            .find(|g| g.part.as_deref() == Some(part))
            .and_then(|g| spec.fixtures.iter().find(|f| Some(f.name.as_str()) == g.feature.as_deref()).map(|f| f.name.as_str()))
    })
}

/// Every part with the first free feature that fits.
pub fn pairs(spec: &Spec) -> Vec<Goal> {
    let mut taken = vec![false; spec.fixtures.len()];
    let mut goals = Vec::new();
    for p in &spec.parts {
        let fits = |f: &Feature| match (&p.kind, f) {
            (Piece::Peg(a), Feature::Hole(b)) => (a.radius - b.radius).abs() < 1e-6,
            (Piece::Gear(_), Feature::Shaft(_)) => true,
            (Piece::Nut(a), Feature::Bolt(b)) => (a.d - b.d).abs() < 1e-6 && (a.pitch - b.pitch).abs() < 1e-9,
            _ => false,
        };
        if let Some(k) = (0..taken.len()).find(|&k| !taken[k] && fits(&spec.fixtures[k].kind)) {
            taken[k] = true;
            let (pred, tol) = match p.kind {
                Piece::Peg(_) => ("inserted", Some(0.001)),
                Piece::Gear(_) => ("meshed", Some(0.001)),
                Piece::Nut(_) => ("threaded", None),
            };
            goals.push(Goal { pred: pred.into(), part: Some(p.name.clone()), feature: Some(spec.fixtures[k].name.clone()), tol });
        }
    }
    goals
}
