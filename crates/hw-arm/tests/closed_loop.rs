use hw_arm::Arm;
use hw_types::{ArmState, Pose, Sense, Setpoint, TaskSetpoint, DT_CTRL};
use nalgebra::{SMatrix, SVector};

const ARM: &str = include_str!("../../../assets/panda/arm.json");
type V7 = SVector<f64, 7>;

/// The model of the controller as the plant. The sensor always reads zero, its bias takes up the weight of the hand.
struct Plant {
    arm: Arm,
    s: Sense,
}

impl Plant {
    fn new() -> Plant {
        let arm = Arm::from_json(ARM).unwrap();
        let s = Sense { q: arm.model.home, ..Sense::default() };
        let mut p = Plant { arm, s };
        p.arm.bias_wrench();
        for _ in 0..200 {
            p.step(&Setpoint::Hold, &[0.0; 7]);
        }
        p
    }

    fn step(&mut self, sp: &Setpoint, outside: &[f64; 7]) -> ArmState {
        let s = self.s;
        self.told(&s, sp, outside)
    }

    /// The controller gets another sample than the true one.
    fn told(&mut self, s: &Sense, sp: &Setpoint, outside: &[f64; 7]) -> ArmState {
        let (tau, state) = self.arm.update(s, sp);
        assert!(tau.iter().zip(&self.arm.model.tau_max).all(|(t, top)| t.abs() <= *top));
        for _ in 0..4 {
            let m = self.arm.mass_matrix(&self.s.q);
            let m = SMatrix::<f64, 7, 7>::from_fn(|r, c| m[r][c]);
            let h = self.arm.bias(&self.s.q, &self.s.qd);
            let force = V7::from_fn(|i, _| tau[i] + outside[i] - h[i] - self.arm.model.damping[i] * self.s.qd[i]);
            let a = m.cholesky().unwrap().solve(&force);
            for i in 0..7 {
                self.s.qd[i] += a[i] * DT_CTRL / 4.0;
                self.s.q[i] += self.s.qd[i] * DT_CTRL / 4.0;
            }
        }
        self.s.t += DT_CTRL;
        state
    }
}

fn hold_here(p: &Plant) -> TaskSetpoint {
    let at = p.arm.fk(&p.s.q);
    TaskSetpoint {
        frame: at,
        tip: Pose::IDENTITY,
        pose_ref: Pose::IDENTITY,
        stiffness: [1000.0, 1000.0, 1000.0, 75.0, 75.0, 75.0],
        zeta: [1.0; 6],
        posture: p.s.q,
        ..TaskSetpoint::default()
    }
}

#[test]
fn hold_carries_the_arm() {
    let mut p = Plant::new();
    for _ in 0..500 {
        p.step(&Setpoint::Hold, &[0.0; 7]);
    }
    assert!((0..7).all(|i| (p.s.q[i] - p.arm.model.home[i]).abs() < 1e-3));
    p.s.q[2] = f64::NAN;
    let (tau, _) = p.arm.update(&p.s, &Setpoint::Hold);
    assert!(tau.iter().all(|t| t.is_finite()));
}

#[test]
fn a_missing_number_does_not_drop_the_arm() {
    let mut p = Plant::new();
    let sp = Setpoint::Task(hold_here(&p));
    let hurt: [fn(&mut Sense); 4] =
        [|s| s.q[1] = f64::NAN, |s| s.qd[3] = f64::INFINITY, |s| s.ft_raw[2] = f64::NAN, |s| s.ft_raw[4] = 1e300];
    for (i, hurt) in hurt.iter().enumerate() {
        for n in 0..300 {
            let mut s = p.s;
            if n < 100 {
                hurt(&mut s);
            }
            let w = p.told(&s, &sp, &[0.0; 7]).w_ext_c;
            assert!(w.iter().all(|x| if n < 100 { x.is_nan() } else { x.abs() < 0.2 }), "{i} {n}: {w:?}");
        }
        let off = (0..7).map(|k| (p.s.q[k] - p.arm.model.home[k]).abs()).fold(0.0, f64::max);
        assert!(off < 2e-3, "{i}: {off} rad");
    }
    let mut lost = hold_here(&p);
    lost.pose_ref.p[0] = f64::NAN;
    let (tau, _) = p.arm.update(&p.s, &Setpoint::Task(lost));
    let weight = p.arm.bias(&p.s.q, &p.s.qd);
    assert!((0..7).all(|i| (tau[i] - weight[i]).abs() < 1.5), "{tau:?} {weight:?}");
}

#[test]
fn step_of_the_reference_settles() {
    let mut p = Plant::new();
    let mut t = hold_here(&p);
    t.pose_ref.p = [0.02, -0.01, 0.01];
    let mut most = 0f64;
    for _ in 0..1500 {
        let s = p.step(&Setpoint::Task(t), &[0.0; 7]);
        most = most.max(s.tip_in_c.p[0]);
    }
    let end = p.step(&Setpoint::Task(t), &[0.0; 7]);
    assert!((0..3).all(|i| (end.tip_in_c.p[i] - t.pose_ref.p[i]).abs() < 1e-4), "{:?}", end.tip_in_c);
    assert!(most < 0.0205 && !end.saturated && !end.pushed, "{most} {end:?}");
}

#[test]
fn residual_reads_a_joint_torque() {
    let mut p = Plant::new();
    let sp = Setpoint::Task(hold_here(&p));
    let outside = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0];
    let states: Vec<_> = (0..200).map(|_| p.step(&sp, &outside)).collect();
    assert!((states[100].residual[3] - 0.95 * 5.0).abs() < 0.1, "{:?}", states[100].residual);
    assert!((0..7).all(|i| i == 3 || states[199].residual[i].abs() < 0.05));
    assert!(!states[10].pushed && states[199].pushed);
}
