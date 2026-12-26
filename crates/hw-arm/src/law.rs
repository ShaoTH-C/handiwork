use hw_types::{ArmState, Pose, TaskSetpoint};

const FORCE_GAIN: f64 = 0.5;
const FORCE_INTEGRAL: f64 = 5.0;
const INTEGRAL_MAX: [f64; 6] = [10.0, 10.0, 10.0, 1.0, 1.0, 1.0];
/// a step of `twist_ref` stays harmless
const LEAD_MAX: [f64; 6] = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0];
const SPEED_MAX: [f64; 6] = [0.03, 0.03, 0.03, 0.5, 0.5, 0.5];
const SIGMA_SMALL: f64 = 0.03;

#[derive(Clone, Debug)]
pub struct Law {
    pub(crate) dt: f64,
    /// of the force axes, N s/m and N m s/rad
    pub damping: [f64; 6],
    axes: Option<[bool; 6]>,
    integral: [f64; 6],
    reference: Option<(Pose, [f64; 6])>,
}

/// At the tip, along the axes of C.
#[derive(Clone, Copy, Debug, Default)]
pub struct Effort {
    pub force: [f64; 6],
    pub lead: [f64; 6],
}

impl Law {
    pub fn new(dt: f64) -> Law {
        Law { dt, damping: [40.0, 40.0, 40.0, 2.0, 2.0, 2.0], axes: None, integral: [0.0; 6], reference: None }
    }

    pub fn reset(&mut self) {
        self.axes = None;
        self.reference = None;
    }

    pub fn step(&mut self, t: &TaskSetpoint, now: &ArmState, mass: &[f64; 6]) -> Effort {
        if self.axes != Some(t.force_axis) {
            self.axes = Some(t.force_axis);
            self.integral = [0.0; 6];
        }
        let mut out = Effort::default();
        if let Some((frame, last)) = self.reference {
            if frame == t.frame {
                out.lead = std::array::from_fn(|i| (t.twist_ref[i] - last[i]) / self.dt);
            }
        }
        self.reference = Some((t.frame, t.twist_ref));
        for i in 0..6 {
            out.lead[i] = if t.force_axis[i] { 0.0 } else { out.lead[i].clamp(-LEAD_MAX[i], LEAD_MAX[i]) };
        }
        let weight = (now.sigma_min / SIGMA_SMALL).min(1.0);
        let rot = now.tip_in_c.rot_error(&t.pose_ref);
        for i in 0..6 {
            let v = now.tip_twist_c[i];
            out.force[i] = if t.force_axis[i] {
                self.press(i, t, now.w_ext_c[i], v, mass[i], weight)
            } else {
                let e = if i < 3 { t.pose_ref.p[i] - now.tip_in_c.p[i] } else { rot[i - 3] };
                let spring = t.stiffness[i] * weight;
                spring * e + 2.0 * t.zeta[i] * (spring * mass[i]).sqrt() * (t.twist_ref[i] - v)
            };
        }
        out
    }

    fn press(&mut self, i: usize, t: &TaskSetpoint, f: f64, v: f64, mass: f64, weight: f64) -> f64 {
        let goal = t.wrench_ref[i] * weight;
        let want = goal + FORCE_GAIN * (goal - f) + self.integral[i];
        // an impact peak must not make the arm let go
        let drive = if goal > 0.0 { want.max(0.5 * goal) } else { want.min(0.5 * goal) };
        let drive = if goal == 0.0 { want } else { drive };
        let u = -drive - self.damping[i] * v;
        let top = if t.twist_ref[i] == 0.0 { SPEED_MAX[i] } else { t.twist_ref[i].abs() };
        // speeds up gently towards the contact for a soft landing, gives way at once
        let quick = 0.3 * mass / self.dt;
        let slow = if goal == 0.0 { quick } else { quick.min(0.5 * goal.abs() / top) };
        let (down, up) = if goal > 0.0 { (slow, quick) } else { (quick, slow) };
        let free = u + f;
        // faster than allowed the bounds cross, then the braking one counts
        let (lo, hi) = (down * (-top - v), up * (top - v));
        let net = if v > 0.0 { free.max(lo).min(hi) } else { free.min(hi).max(lo) };
        if net == free && drive == want {
            let sum = self.integral[i] + FORCE_INTEGRAL * (goal - f) * self.dt;
            self.integral[i] = sum.clamp(-INTEGRAL_MAX[i], INTEGRAL_MAX[i]);
        }
        net - f
    }
}
