use crate::model::{M6, V6, V7};
use hw_types::DT_CTRL;

const LIMIT: [f64; 7] = [4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5];
const TICKS: usize = 30;
const RHO: f64 = 1e-3;

#[derive(Clone, Debug)]
struct Momentum {
    gain: f64,
    dt: f64,
    sum: Vec<f64>,
    r: Vec<f64>,
    live: bool,
}

impl Momentum {
    fn new(joints: usize, dt: f64, gain: f64) -> Momentum {
        Momentum { gain, dt, sum: vec![0.0; joints], r: vec![0.0; joints], live: false }
    }

    /// `p` = M qd now, `drive` = tau - D qd + Mdot qd - c - g since the last call.
    fn step(&mut self, p: &[f64], drive: &[f64]) {
        for i in 0..self.r.len() {
            self.sum[i] = if self.live { self.sum[i] + (drive[i] + self.r[i]) * self.dt } else { p[i] - self.r[i] / self.gain };
            self.r[i] = (p[i] - self.sum[i]) * self.gain;
        }
        self.live = true;
    }
}

/// Joint torques from outside, out of the momentum of any arm.
#[derive(Clone, Debug)]
pub struct Observer {
    core: Momentum,
    last: Option<[Vec<f64>; 3]>,
}

impl Observer {
    /// The estimate lags by 1 / `gain` seconds, 30 is a good start.
    pub fn new(joints: usize, period: f64, gain: f64) -> Observer {
        Observer { core: Momentum::new(joints, period, gain), last: None }
    }

    pub fn rebase(&mut self) {
        self.core.live = false;
    }

    /// `mass` row by row, `bias` against gravity, Coriolis forces and friction, `tau` of the motors since the last call.
    /// With a number missing it says what it said last.
    pub fn step(&mut self, mass: &[f64], bias: &[f64], qd: &[f64], tau: &[f64]) -> &[f64] {
        if !mass.iter().chain(bias).chain(qd).chain(tau).all(|x| x.is_finite()) {
            self.rebase();
            return &self.core.r;
        }
        let n = self.core.r.len();
        let of = |m: &[f64], v: &[f64], i: usize| (0..n).map(|j| m[n * i + j] * v[j]).sum::<f64>();
        let p: Vec<f64> = (0..n).map(|i| of(mass, qd, i)).collect();
        let [m0, h0, v0] = self.last.take().unwrap_or([mass.to_vec(), bias.to_vec(), qd.to_vec()]);
        let v: Vec<f64> = (0..n).map(|i| 0.5 * (qd[i] + v0[i])).collect();
        let turn = |i: usize| (of(mass, &v, i) - of(&m0, &v, i)) / self.core.dt;
        let drive: Vec<f64> = (0..n).map(|i| tau[i] + turn(i) - 0.5 * (bias[i] + h0[i])).collect();
        self.core.step(&p, &drive);
        self.last = Some([mass.to_vec(), bias.to_vec(), qd.to_vec()]);
        &self.core.r
    }

    /// At the point of `jacobian`, which comes row by row.
    pub fn wrench(&self, jacobian: &[f64]) -> [f64; 6] {
        let r = &self.core.r;
        let n = r.len();
        let row = |i: usize| &jacobian[n * i..n * (i + 1)];
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let square = M6::from_fn(|i, j| dot(row(i), row(j))) + M6::identity() * (RHO * RHO);
        square.cholesky().map_or([0.0; 6], |c| c.solve(&V6::from_fn(|i, _| dot(row(i), r))).into())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Guard {
    core: Momentum,
    drive: V7,
    wrist: V7,
    over: usize,
}

impl Guard {
    pub fn new(gain: f64) -> Guard {
        Guard { core: Momentum::new(7, DT_CTRL, gain), drive: V7::zeros(), wrist: V7::zeros(), over: 0 }
    }

    pub fn rebase(&mut self) {
        self.core.live = false;
    }

    pub fn step(&mut self, p: &V7, wrist: &V7) {
        self.core.step(p.as_slice(), self.drive.as_slice());
        self.wrist += (wrist - self.wrist) * (self.core.gain * DT_CTRL);
        let push = self.push();
        let high = (0..7).any(|i| push[i].abs() > LIMIT[i]);
        self.over = if high { self.over + 1 } else { 0 };
    }

    pub fn drive(&mut self, d: V7) {
        self.drive = d;
    }

    pub fn torque(&self) -> V7 {
        V7::from_column_slice(&self.core.r)
    }

    pub fn push(&self) -> V7 {
        self.torque() - self.wrist
    }

    pub fn pushed(&self) -> bool {
        self.over >= TICKS
    }
}
