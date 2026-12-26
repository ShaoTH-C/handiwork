//! The engine in a world where nothing moves.

use hw_arm::Arm;
use hw_skill::{Camera, Engine};
use serde_json::{json, Value};

const ARM: &str = include_str!("../../../assets/panda/arm.json");
const PANDA: &str = include_str!("../../../assets/panda/panda.xml");
const JOB: &str = include_str!("../../../jobs/board.json");

fn manifest() -> Value {
    let job: Value = serde_json::from_str(JOB).unwrap();
    let mut spec = job["scene"].clone();
    spec["goals"] = job["goals"].clone();
    serde_json::from_str(&hw_scene::build(&spec.to_string(), PANDA).unwrap().manifest_json).unwrap()
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().filter_map(Value::as_f64).collect()
}

/// The camera sees `bench`, its first frame comes late.
fn play(engine: &mut Engine, bench: &Value, turned: f64, ticks: u32) -> Vec<f64> {
    let mut camera = Camera::new(&bench.to_string(), 5e-3, 2);
    let mut rows = vec![];
    for b in std::iter::once(&bench["board"]).chain(bench["parts"].as_array().unwrap()) {
        rows.push(b["id"].as_f64().unwrap());
        rows.extend(numbers(&b["pose"]));
    }
    let mut sense = [0.0; 22];
    sense[1..8].copy_from_slice(&numbers(&bench["home"]));
    sense[1] += turned;
    sense[15] = 0.08;
    let mut all = vec![];
    for k in 0..ticks {
        if k % 200 == 150 {
            engine.observe(&camera.observe(&rows));
        }
        sense[0] = 1e-3 * f64::from(k);
        all.extend(engine.tick(&sense));
    }
    all
}

fn commands(manifest: &Value, bench: &Value, job: &str, turned: f64) -> Vec<f64> {
    play(&mut Engine::new(ARM, &manifest.to_string(), job, 1).unwrap(), bench, turned, 1400)
}

#[test]
fn the_poses_in_the_manifest_change_nothing() {
    let bench = manifest();
    let mut lies = bench.clone();
    lies["board"]["pose"] = json!([0.3, 0.2, 0.4, 0.8, 0.0, 0.0, 0.6]);
    for p in lies["parts"].as_array_mut().unwrap() {
        p["pose"] = json!([-2.0, 5.0, 1.0, 0.6, 0.0, 0.8, 0.0]);
    }
    for (job, turned) in [(JOB, 0.0), (r#"{ "goals": [] }"#, 0.8)] {
        let (told, lied) = (commands(&bench, &bench, job, turned), commands(&lies, &bench, job, turned));
        let first = told.iter().zip(&lied).position(|(a, b)| a != b);
        assert_eq!(first.map(|i| i / 10), None, "first tick with another command");
    }
}

#[test]
fn a_missing_number_ends_the_skill_and_the_arm_holds_its_weight() {
    let bench = manifest();
    let mut engine = Engine::new(ARM, &bench.to_string(), JOB, 1).unwrap();
    play(&mut engine, &bench, 0.0, 1400);
    engine.drain_events();
    let q: [f64; 7] = numbers(&bench["home"]).try_into().unwrap();
    let weight = Arm::from_json(ARM).unwrap().bias(&q, &[0.0; 7]);
    let mut tel = [0.0; hw_types::TEL_LEN];
    for i in [1, 9, 17, 15] {
        for k in 0..800 {
            let mut sense = [0.0; 22];
            sense[1..8].copy_from_slice(&q);
            sense[15] = 0.08;
            sense[0] = 1.4 + 1e-3 * f64::from(k);
            sense[i] = if k < 50 { f64::NAN } else { sense[i] };
            let cmd = engine.tick(&sense);
            let off = (0..7).map(|i| (cmd[i] - weight[i]).abs()).fold(0.0, f64::max);
            assert!(cmd.iter().all(|x| x.is_finite()) && (off < 1e-6 || !(20..50).contains(&k)), "{i} {k}: {off} N m");
            engine.telemetry(&mut tel);
            assert!(tel.iter().all(|x| x.is_finite()) && (tel[4] as u32 & 8 != 0) == (k < 50), "{i} {k}: {}", tel[4]);
        }
        let events: Vec<Value> = serde_json::from_str(&engine.drain_events()).unwrap();
        let of = |kind: &str| events.iter().filter(|e| e["kind"] == kind).count();
        assert!(of("fault") == 1 && of("skill_start") > 0, "{events:?}");
    }
}

#[test]
fn an_option_says_what_it_can_be() {
    let mut engine = Engine::new(ARM, &manifest().to_string(), JOB, 1).unwrap();
    let mut wrong = |key: &str, value: f64| engine.set_option(key, value).unwrap_err();
    assert_eq!(wrong("search_lean", 3.0), "search_lean = 3, but it is 0 to 0.2 rad");
    for (key, bad, word) in [
        ("search", 3.0, "0, 1 or 2"),
        ("search_pitch", -1e-3, "0.02 m"),
        ("search_speed", 0.0, "m/s"),
        ("search_ahead", 0.5, "0 or 1"),
        ("ft_noise", f64::NAN, "100 times"),
        ("camera_error", 5.0, "0.05 m"),
        ("lean", 0.05, "unknown option lean"),
    ] {
        let e = wrong(key, bad);
        assert!(e.contains(word) && e.contains(key), "{e}");
    }
    for (key, good) in [("search", 2.0), ("search_lean", 0.05), ("search_ahead", 1.0), ("camera_error", 0.0)] {
        engine.set_option(key, good).unwrap();
    }
    let job = |options: &str| format!("{{\"goals\": [], \"options\": {options}}}");
    assert!(engine.set_goals(&job("{\"ft_noise\": -1}")).unwrap_err().contains("ft_noise = -1"));
}

#[test]
fn an_arm_that_is_held_fast_says_so_and_goes_on() {
    let bench = manifest();
    let mut engine = Engine::new(ARM, &bench.to_string(), JOB, 1).unwrap();
    play(&mut engine, &bench, 0.0, 8000);
    let events: Vec<Value> = serde_json::from_str(&engine.drain_events()).unwrap();
    let i = events.iter().position(|e| e["detail"] == "hold").expect("it was pushed");
    let (held, next) = (&events[i], &events[i + 1]);
    assert_eq!((held["kind"].as_str(), held["why"].as_str()), (Some("phase"), Some("somebody pushes the arm")));
    let wait = next["t"].as_f64().unwrap() - held["t"].as_f64().unwrap();
    assert!(next["kind"] == "phase" && (wait - 3.0).abs() < 2e-3, "{held} {next}");
}
