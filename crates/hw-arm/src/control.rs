use crate::ik::{sigma_min, IkError};
use crate::law::Law;
use crate::model::{frame7, mat3, Body, Kin, Model, GRAVITY, J67, M3, M6, M7, V3, V6, V7};
use crate::observer::Guard;
use crate::wrench::Strain;
use hw_types::{ArmState, Payload, Pose, Sense, Setpoint, TaskSetpoint, DT_CTRL};

const BANDWIDTH: f64 = 25.0;
const HOLD_DAMPING: f64 = 10.0;
const ELBOW_STIFFNESS: f64 = 1500.0;
const NULL_STIFFNESS: [f64; 2] = [3.0, 40.0];
const RHO: f64 = 1e-3;
const TAU_STEP: f64 = 1000.0 * DT_CTRL;
/// no joint and no sensor gets there, and a number that is none does not either
const ABSURD: f64 = 1e6;

#[derive(Clone, Debug)]
pub struct Arm {
    pub model: Model,
    payload: Option<Payload>,
    bodies: [Body; 7],
    distal: Body,
    wrist: Strain,
    observer: Guard,
    /// a faster one, holds the tool still while somebody pushes the arm
    brace: Guard,
    slide: V7,
    last: Option<V7>,
    /// joints and state of the last whole sample
    seen: ([f64; 7], ArmState),
    law: Law,
    weak: V6,
}

struct Torque {
    keep: V7,
    task: V7,
    null: V7,
}

fn brake(keep: V7, qd: &V7) -> Torque {
    Torque { keep, task: qd * -HOLD_DAMPING, null: V7::zeros() }
}

fn whole(x: &[f64]) -> bool {
    x.iter().all(|x| x.abs() < ABSURD)
}

impl Arm {
    pub fn from_json(arm_json: &str) -> Result<Arm, String> {
        let model = Model::from_json(arm_json)?;
        let mut arm = Arm {
            seen: (model.home, ArmState::default()),
            payload: None,
            bodies: model.links,
            distal: model.hand,
            model,
            wrist: Strain::new(),
            observer: Guard::new(30.0),
            brace: Guard::new(100.0),
            slide: V7::repeat(1.0),
            last: None,
            law: Law::new(DT_CTRL),
            weak: V6::repeat(1.0),
        };
        arm.set_payload(None);
        Ok(arm)
    }

    pub fn payload(&self) -> Option<Payload> {
        self.payload
    }

    pub fn set_payload(&mut self, p: Option<Payload>) {
        self.payload = p;
        self.distal = self.model.hand;
        if let Some(p) = p {
            self.distal = self.distal.join(&Body::new(p.mass, p.com, p.inertia).moved(&self.model.tcp));
        }
        self.bodies[6] = self.model.links[6].join(&self.distal);
        self.observer.rebase();
        self.brace.rebase();
    }

    /// Averages the next 0.1 s, which must be free air.
    pub fn bias_wrench(&mut self) {
        self.wrist.take_bias();
    }

    pub fn fk(&self, q: &[f64; 7]) -> Pose {
        self.model.tool(&self.model.kin(q))
    }

    pub fn ik(&self, target: &Pose, seed: &[f64; 7], posture: &[f64; 7]) -> Result<[f64; 7], IkError> {
        self.model.ik(target, seed, posture)
    }

    pub fn jacobian(&self, q: &[f64; 7]) -> [[f64; 7]; 6] {
        let k = self.model.kin(q);
        let j = k.jacobian(&self.model.tool(&k).p.into());
        std::array::from_fn(|r| std::array::from_fn(|c| j[(r, c)]))
    }

    pub fn mass_matrix(&self, q: &[f64; 7]) -> [[f64; 7]; 7] {
        let m = self.model.kin(q).mass_matrix(&self.bodies, &self.model.armature);
        std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
    }

    pub fn bias(&self, q: &[f64; 7], qd: &[f64; 7]) -> [f64; 7] {
        self.inverse_dynamics(q, qd, &[0.0; 7])
    }

    /// Without joint damping.
    pub fn inverse_dynamics(&self, q: &[f64; 7], qd: &[f64; 7], qdd: &[f64; 7]) -> [f64; 7] {
        self.model.kin(q).rnea(&self.bodies, &self.model.armature, &(*qd).into(), &(*qdd).into()).into()
    }

    pub fn sigma_min(&self, q: &[f64; 7]) -> f64 {
        let k = self.model.kin(q);
        let j = k.jacobian(&self.model.tool(&k).p.into());
        sigma_min(&j, &mut V6::repeat(1.0), 30)
    }

    /// With a number missing in the sample the arm brakes and holds its weight, `w_ext_c` is NAN and the rest of the state old.
    pub fn update(&mut self, s: &Sense, sp: &Setpoint) -> ([f64; 7], ArmState) {
        if !(whole(&s.q) && whole(&s.qd) && whole(&s.ft_raw)) {
            return self.stop(s);
        }
        let qd = V7::from(s.qd);
        let k = self.model.kin(&s.q);
        let m = k.mass_matrix(&self.bodies, &self.model.armature);
        let h = k.rnea(&self.bodies, &self.model.armature, &qd, &V7::zeros());
        let tool = self.model.tool(&k);

        let (fast, slow) = self.wrist.step(&self.model, &k, &self.distal, &qd, &s.ft_raw);
        let late = self.wrist.delay(&tool);
        let sensor = frame7(&k) * self.model.ft;
        let js = k.jacobian(&sensor.p.into());
        let (p, felt) = (m * qd, js.transpose() * turn6(&mat3(&sensor), &fast));
        self.observer.step(&p, &felt);
        self.brace.step(&p, &felt);

        let (frame, tip) = match sp {
            Setpoint::Task(t) => (t.frame, t.tip),
            _ => (Pose::IDENTITY, Pose::IDENTITY),
        };
        let to_c = frame.inv();
        let tip_w = tool * tip;
        let j = k.jacobian(&tip_w.p.into());
        let rc = mat3(&frame);
        let twist = turn6(&rc.transpose(), &(j * qd));
        let tip_in_c_f = to_c * late * tip;
        let at_tip = (self.model.ft.inv() * self.model.tcp * tip).inv().wrench(slow.into());
        let w_ext = turn6(&mat3(&tip_in_c_f), &at_tip.into());
        let sigma = sigma_min(&j, &mut self.weak, if self.last.is_some() { 2 } else { 30 });
        let mut state = ArmState {
            tool,
            tip_in_c: to_c * tip_w,
            tip_in_c_f,
            tip_twist_c: twist.into(),
            w_ext_c: w_ext.into(),
            residual: self.observer.torque().into(),
            pushed: self.observer.pushed(),
            sigma_min: sigma,
            saturated: false,
        };

        if !matches!(sp, Setpoint::Task(_)) {
            self.law.reset();
        }
        let mut torque = match sp {
            Setpoint::Hold => brake(h, &qd),
            Setpoint::Joint { q, qd: v, qdd } => {
                let (e, de) = (V7::from(*q) - V7::from(s.q), V7::from(*v) - qd);
                let a = V7::from(*qdd) + e * (BANDWIDTH * BANDWIDTH) + de * (2.0 * BANDWIDTH);
                Torque { keep: h, task: m * a + self.model.damping.component_mul(&V7::from(*v)), null: V7::zeros() }
            }
            Setpoint::Task(t) => {
                let drift = k.motion(&tip_w.p.into(), &qd, &V7::zeros());
                let drift = V6::from_iterator([drift.a - V3::z() * GRAVITY, drift.dw].iter().flatten().copied());
                self.task(t, &state, &k, &m, h + self.model.damping.component_mul(&qd), &j, &drift, &rc, &s.q, &qd)
            }
        };
        if !whole((torque.task + torque.null).as_slice()) {
            self.law.reset();
            torque = brake(h, &qd);
        }
        let tau = self.limit(&torque, &mut state.saturated);
        let drive = tau - self.model.damping.component_mul(&qd) + self.mass_rate(&s.q, &qd) - h;
        self.observer.drive(drive);
        self.brace.drive(drive);
        self.last = Some(tau);
        self.seen = (s.q, state);
        (tau.into(), state)
    }

    fn stop(&mut self, s: &Sense) -> ([f64; 7], ArmState) {
        let (q, state) = self.seen;
        let q = if whole(&s.q) { s.q } else { q };
        let qd = if whole(&s.qd) { V7::from(s.qd) } else { V7::zeros() };
        let h = self.model.kin(&q).rnea(&self.bodies, &self.model.armature, &qd, &V7::zeros());
        self.wrist.restart();
        self.observer.rebase();
        self.brace.rebase();
        self.law.reset();
        let tau = self.limit(&brake(h, &qd), &mut false);
        self.last = Some(tau);
        (tau.into(), ArmState { w_ext_c: [f64::NAN; 6], ..state })
    }

    fn task(
        &mut self,
        t: &TaskSetpoint,
        now: &ArmState,
        k: &Kin,
        m: &M7,
        keep: V7,
        j: &J67,
        drift: &V6,
        rc: &M3,
        q: &[f64; 7],
        qd: &V7,
    ) -> Torque {
        let Some(m) = m.cholesky() else {
            return Torque { keep, task: V7::zeros(), null: V7::zeros() };
        };
        let mj = m.solve(&j.transpose());
        let Some(lambda) = (j * mj + M6::identity() * (RHO * RHO)).cholesky().map(|c| c.inverse()) else {
            return Torque { keep, task: V7::zeros(), null: V7::zeros() };
        };
        let mass = std::array::from_fn(|i| {
            let axis: V3 = rc.column(i % 3).into_owned();
            let b = 3 * (i / 3);
            axis.dot(&(lambda.fixed_view::<3, 3>(b, b) * axis))
        });
        let e = self.law.step(t, now, &mass);
        let push = lambda * (mj.transpose() * self.brace.push());
        let inertia = lambda * (turn6(rc, &e.lead.into()) - drift);
        let task = j.transpose() * (turn6(rc, &e.force.into()) + inertia - push);
        // stiffness against swinging the elbow is felt in N/m at the elbow, whatever the joints have to turn for it
        let n = self.slide - mj * (lambda * (j * self.slide));
        let n = if n.norm() > 1e-3 { n.normalize() } else { V7::repeat(1.0).normalize() };
        self.slide = n;
        let swing = (0..3).map(|i| k.z[i].cross(&(k.p[3] - k.p[i])) * n[i]).sum::<V3>().norm();
        let stiff = (ELBOW_STIFFNESS * swing * swing).clamp(NULL_STIFFNESS[0], NULL_STIFFNESS[1]);
        let mut hold = V7::zeros();
        let l = m.l();
        for i in 0..7 {
            hold[i] = stiff * (t.posture[i] - q[i]) - 2.0 * (stiff * l.row(i).norm_squared()).sqrt() * qd[i];
        }
        let null = hold - j.transpose() * (lambda * (mj.transpose() * hold));
        Torque { keep, task, null }
    }

    fn limit(&self, t: &Torque, saturated: &mut bool) -> V7 {
        let top = V7::from(self.model.tau_max);
        let share = |base: &V7, part: &V7| {
            let mut s = 1.0f64;
            for i in 0..7 {
                let room = if part[i] > 0.0 { top[i] - base[i] } else { top[i] + base[i] };
                if part[i] != 0.0 {
                    s = s.min(room.max(0.0) / part[i].abs());
                }
            }
            s
        };
        let a = share(&t.keep, &t.task);
        let base = t.keep + t.task * a;
        let b = share(&base, &t.null);
        *saturated = a < 1.0 || b < 1.0;
        let mut tau = base + t.null * b;
        for i in 0..7 {
            if let Some(last) = &self.last {
                tau[i] = tau[i].clamp(last[i] - TAU_STEP, last[i] + TAU_STEP);
            }
            tau[i] = tau[i].clamp(-top[i], top[i]);
        }
        tau
    }

    fn mass_rate(&self, q: &[f64; 7], qd: &V7) -> V7 {
        const E: f64 = 1e-4;
        let at = |e: f64| {
            let q = std::array::from_fn(|i| q[i] + e * qd[i]);
            self.model.kin(&q).mass_matrix(&self.bodies, &self.model.armature)
        };
        (at(E) - at(-E)) * qd / (2.0 * E)
    }
}

fn turn6(r: &M3, w: &V6) -> V6 {
    let a = r * w.fixed_rows::<3>(0);
    let b = r * w.fixed_rows::<3>(3);
    V6::new(a.x, a.y, a.z, b.x, b.y, b.z)
}
