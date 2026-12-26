use hw_arm::Arm;
use hw_types::{v3, Pcg32, Pose};
use serde::Deserialize;

const ARM: &str = include_str!("../../../assets/panda/arm.json");

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct Sample {
    q: [f64; 7],
    qd: [f64; 7],
    M: Vec<f64>,
    bias: Vec<f64>,
    J: Vec<f64>,
    tcp: Pose,
}

#[derive(Deserialize)]
struct Reference {
    samples: Vec<Sample>,
}

fn miss<'a>(ours: impl IntoIterator<Item = &'a f64>, theirs: &[f64]) -> f64 {
    let top = theirs.iter().fold(0f64, |a, x| a.max(x.abs()));
    ours.into_iter().zip(theirs).fold(0f64, |a, (x, y)| a.max((x - y).abs())) / top
}

#[test]
fn same_as_mujoco() {
    let arm = Arm::from_json(ARM).unwrap();
    let path = std::env::var("HW_REFERENCE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/reference.json").into());
    let r: Reference = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut worst = [0f64; 5];
    for s in &r.samples {
        let t = arm.fk(&s.q);
        let e = [
            miss(arm.mass_matrix(&s.q).as_flattened(), &s.M),
            miss(&arm.bias(&s.q, &s.qd), &s.bias),
            miss(arm.jacobian(&s.q).as_flattened(), &s.J),
            v3::norm(v3::sub(t.p, s.tcp.p)),
            v3::norm(t.rot_error(&s.tcp)),
        ];
        worst = std::array::from_fn(|i| worst[i].max(e[i]));
    }
    println!(
        "{} states: M {:.1e} bias {:.1e} J {:.1e} position {:.1e} rotation {:.1e}",
        r.samples.len(),
        worst[0],
        worst[1],
        worst[2],
        worst[3],
        worst[4]
    );
    assert!(worst.iter().all(|e| *e < 1e-9), "{worst:?}");
}

fn random_q(arm: &Arm, g: &mut Pcg32) -> [f64; 7] {
    std::array::from_fn(|i| g.uniform(arm.model.q_min[i], arm.model.q_max[i]))
}

#[test]
fn newton_euler_agrees_with_mass_matrix() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(5);
    for _ in 0..200 {
        let q = random_q(&arm, &mut g);
        let qd: [f64; 7] = std::array::from_fn(|_| g.normal());
        let qdd: [f64; 7] = std::array::from_fn(|_| 5.0 * g.normal());
        let (m, h) = (arm.mass_matrix(&q), arm.bias(&q, &qd));
        let tau = arm.inverse_dynamics(&q, &qd, &qdd);
        for i in 0..7 {
            let direct: f64 = (0..7).map(|j| m[i][j] * qdd[j]).sum::<f64>() + h[i];
            assert!((tau[i] - direct).abs() < 1e-10, "{} {direct}", tau[i]);
        }
    }
}

#[test]
fn jacobian_is_the_derivative_of_fk() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(6);
    for _ in 0..50 {
        let q = random_q(&arm, &mut g);
        let j = arm.jacobian(&q);
        for k in 0..7 {
            let at = |d: f64| {
                let mut q = q;
                q[k] += d;
                arm.fk(&q)
            };
            let (a, b) = (at(-1e-5), at(1e-5));
            let (v, w) = (v3::sub(b.p, a.p), a.rot_error(&b));
            for i in 0..3 {
                assert!((v[i] / 2e-5 - j[i][k]).abs() < 1e-7 && (w[i] / 2e-5 - j[3 + i][k]).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn ik_round_trip() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(7);
    let home = arm.model.home;
    let (mut lost, mut worst) = (0, 0f64);
    for _ in 0..1000 {
        let goal = arm.fk(&random_q(&arm, &mut g));
        match arm.ik(&goal, &home, &home) {
            Ok(q) => {
                assert!(arm.model.within_limits(&q));
                let t = arm.fk(&q);
                worst = worst.max(v3::norm(v3::sub(t.p, goal.p))).max(v3::norm(t.rot_error(&goal)));
            }
            Err(_) => lost += 1,
        }
    }
    println!("lost {lost}, worst error {worst:.1e}");
    assert!(lost == 0 && worst < 1e-6);
}

#[test]
fn branches_are_exact() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(8);
    for _ in 0..500 {
        let q = random_q(&arm, &mut g);
        let goal = arm.fk(&q);
        let mut same = false;
        arm.model.branches(&goal, q[6], |s| {
            let t = arm.fk(&s);
            assert!(v3::norm(v3::sub(t.p, goal.p)) < 1e-8 && v3::norm(t.rot_error(&goal)) < 1e-7);
            same |= (0..7).all(|i| (s[i] - q[i]).abs() < 1e-5);
        });
        assert!(same, "{q:?}");
    }
}
