use hw_arm::Arm;
use hw_plan::{best_posture, clearance, plan_line, plan_move, Box3, JointTraj, PlanError};
use hw_types::{v3, Pcg32, Pose};

const ARM: &str = include_str!("../../../assets/panda/arm.json");
const DOWN: [f64; 4] = [0.0, 1.0, 0.0, 0.0];
const PRESS: [f64; 6] = [0.0, 0.0, 12.0, 0.0, 0.0, 0.0];

fn boxes() -> Vec<Box3> {
    let at = |x, y, z, half| Box3 { pose: Pose { p: [x, y, z], ..Pose::IDENTITY }, half };
    vec![at(0.5, 0.0, 0.015, [0.16, 0.12, 0.015]), at(0.55, 0.05, 0.045, [0.01, 0.01, 0.015])]
}

fn consistent(t: &JointTraj) {
    let n = t.q.len();
    assert_eq!((t.qd.len(), t.qdd.len()), (n, n));
    for k in 0..7 {
        assert!(t.qd[0][k].abs() < 1e-9 && t.qd[n - 1][k].abs() < 1e-9);
        for i in 1..n - 1 {
            let v = (t.q[i + 1][k] - t.q[i - 1][k]) / (2.0 * t.dt);
            assert!((v - t.qd[i][k]).abs() < 2e-3, "joint {k} sample {i}: {v} {}", t.qd[i][k]);
            assert!((t.q[i + 1][k] - t.q[i][k]).abs() < 3e-3);
        }
    }
}

#[test]
fn moves_over_the_bench() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(11);
    let mut q = arm.model.home;
    let (mut slowest, mut longest) = (0f64, 0f64);
    for i in 0..60 {
        let turn = Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], g.uniform(-1.5, 1.5));
        let down = Pose::new([0.0; 3], DOWN);
        let goal = Pose { p: [g.uniform(0.35, 0.65), g.uniform(-0.25, 0.25), g.uniform(0.05, 0.2)], ..turn * down };
        let clock = std::time::Instant::now();
        let t = plan_move(&arm, &q, &goal, &PRESS, &boxes()).unwrap_or_else(|e| panic!("move {i} to {goal:?}: {e}"));
        slowest = slowest.max(clock.elapsed().as_secs_f64());
        consistent(&t);
        longest = longest.max(t.duration());
        let end = arm.fk(t.q.last().unwrap());
        assert!(v3::norm(v3::sub(end.p, goal.p)) < 1e-6 && v3::norm(end.rot_error(&goal)) < 1e-6);
        assert!(t.q.iter().all(|q| arm.model.within_limits(q)));
        for k in 0..7 {
            let (v, a) = (0.601 * arm.model.qd_max[k], 0.601 * arm.model.qdd_max[k]);
            assert!(t.qd.iter().all(|x| x[k].abs() < v) && t.qdd.iter().all(|x| x[k].abs() < a));
        }
        let gap = t.q.iter().step_by(20).map(|q| clearance(&arm, q, &boxes(), 0.05)).fold(1.0, f64::min);
        assert!(gap > 0.0, "gap {gap}");
        q = *t.q.last().unwrap();
    }
    println!("slowest plan {:.1} ms, longest move {longest:.2} s", slowest * 1e3);
}

/// Every fifth goal is tilted by 45 degrees, the arm carries on from wherever it ended.
#[test]
#[ignore]
fn a_thousand_moves() {
    let arm = Arm::from_json(ARM).unwrap();
    let mut g = Pcg32::new(77);
    let mut q = arm.model.home;
    let mut times = vec![];
    let mut lost = [0; 2];
    for _ in 0..1000 {
        let turn = Pose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], g.uniform(-0.8, 0.8));
        let tilted = g.uniform(0.0, 1.0) < 0.2;
        let tilt = Pose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], if tilted { 0.785 } else { 0.0 });
        let turn = turn * Pose::new([0.0; 3], DOWN) * tilt;
        let goal = Pose { p: [g.uniform(0.35, 0.65), g.uniform(-0.25, 0.25), g.uniform(0.05, 0.2)], ..turn };
        match plan_move(&arm, &q, &goal, &PRESS, &boxes()) {
            Ok(t) => {
                times.push(t.duration());
                q = *t.q.last().unwrap();
            }
            Err(_) => lost[usize::from(tilted)] += 1,
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "median {:.2} s, longest {:.2} s, lost {} upright and {} tilted",
        times[times.len() / 2],
        times[times.len() - 1],
        lost[0],
        lost[1]
    );
    assert_eq!(lost, [0, 0]);
}

#[test]
fn a_peg_that_lies_on_the_table() {
    let arm = Arm::from_json(ARM).unwrap();
    let q0 = [0.3081, 0.4332, 0.1331, -2.3295, -0.1484, 2.7556, 0.9880];
    let goal = Pose::from([0.4117, 0.1166, 0.0573, -0.2089, 0.7740, 0.5044, 0.3206]);
    let t = plan_move(&arm, &q0, &goal, &[0.0; 6], &[]).unwrap();
    consistent(&t);
    let end = arm.fk(t.q.last().unwrap());
    assert!(v3::norm(v3::sub(end.p, goal.p)) < 1e-6 && t.duration() < 8.0);
}

#[test]
fn a_joint_against_its_stop() {
    let arm = Arm::from_json(ARM).unwrap();
    let q0 = [1.327, 0.906, -1.309, -2.298, 1.168, 2.167, 2.8981];
    let t = plan_move(&arm, &q0, &arm.fk(&arm.model.home), &[0.0; 6], &[]).unwrap();
    assert!((0..7).all(|i| (t.q[0][i] - q0[i]).abs() < 2e-3));
}

#[test]
fn named_failures() {
    let arm = Arm::from_json(ARM).unwrap();
    let home = arm.model.home;
    let far = Pose::new([1.4, 0.0, 0.3], DOWN);
    assert_eq!(plan_move(&arm, &home, &far, &PRESS, &[]).unwrap_err(), PlanError::Unreachable);
    let wall = Box3 { pose: Pose { p: [0.5, 0.0, 0.2], ..Pose::IDENTITY }, half: [0.1, 0.1, 0.2] };
    let inside = Pose::new([0.5, 0.0, 0.2], DOWN);
    assert_eq!(plan_move(&arm, &home, &inside, &PRESS, &[wall]).unwrap_err(), PlanError::Collision);
}

#[test]
fn straight_line_stays_straight() {
    let arm = Arm::from_json(ARM).unwrap();
    let home = arm.model.home;
    let start = arm.fk(&home);
    let goal = Pose { p: [start.p[0], start.p[1] + 0.03, start.p[2] - 0.12], ..start };
    let t = plan_line(&arm, &home, &goal, 0.1, 0.5).unwrap();
    consistent(&t);
    let dir = v3::unit(v3::sub(goal.p, start.p));
    for q in &t.q {
        let d = v3::sub(arm.fk(q).p, start.p);
        assert!(v3::norm(v3::cross(d, dir)) < 1e-5);
    }
    let end = arm.fk(t.q.last().unwrap());
    assert!(v3::norm(v3::sub(end.p, goal.p)) < 1e-6);
    let want = v3::norm(v3::sub(goal.p, start.p)) / 0.1 + 0.2;
    assert!((t.duration() - want).abs() < 0.06, "{} {want}", t.duration());
}

#[test]
fn posture_saves_torque() {
    let arm = Arm::from_json(ARM).unwrap();
    let goal = Pose::new([0.5, 0.1, 0.1], DOWN);
    let q = best_posture(&arm, &goal, &PRESS, &boxes()).unwrap();
    let t = arm.fk(&q);
    assert!(v3::norm(v3::sub(t.p, goal.p)) < 1e-9 && arm.sigma_min(&q) > 0.05);
    assert!(clearance(&arm, &q, &boxes(), 0.1) > 0.02);
}
