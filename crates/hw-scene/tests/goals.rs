use serde_json::{json, Value};

fn goals(told: Option<Value>) -> Result<Value, String> {
    let mut spec = json!({
        "fixtures": [
            {"name": "hole", "kind": "hole", "at": [0, 0], "radius": 8e-3, "clearance": 5e-4, "depth": 0.025},
            {"name": "button", "kind": "button", "at": [0.1, 0], "travel": 4e-3, "force": 6.0},
            {"name": "panel", "kind": "surface", "at": [-0.1, 0], "size": [0.08, 0.08]},
        ],
        "parts": [{"name": "peg", "kind": "peg", "pose": [0.4, 0.2, 0.05, 1, 0, 0, 0], "radius": 8e-3, "length": 0.05}],
    });
    if let Some(g) = told {
        spec["goals"] = g;
    }
    let out = hw_scene::build(&spec.to_string(), hw_scene::PLAIN)?;
    Ok(serde_json::from_str::<Value>(&out.manifest_json).unwrap()["goals"].take())
}

#[test]
fn only_what_a_skill_can_do_is_a_goal() {
    let own = goals(None).unwrap();
    assert!(own.as_array().unwrap().len() == 1 && own[0]["pred"] == "inserted", "{own}");
    for pred in ["pressed", "wiped"] {
        let e = goals(Some(json!([{"pred": pred, "feature": "button"}]))).unwrap_err();
        assert_eq!(e, format!("scene spec: goal `{pred}`: expected inserted, meshed, threaded or at"));
    }
}
