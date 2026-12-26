use crate::filter::LowPass;
use crate::model::{frame7, mat3, push, Body, Kin, Model, Motion, GRAVITY, V3, V6, V7};
use crate::tool::{carried, Rate};
use hw_types::{Payload, Pose, DT_CTRL};

/// MuJoCo's sensor reports parent on child.
pub fn from_raw(raw: &[f64; 6]) -> [f64; 6] {
    raw.map(|x| -x)
}

const CUTOFF: f64 = 40.0;
const TARE: f64 = 0.1;
/// no arm speeds up like this, it was moved while nobody looked; m/s^2 and rad/s^2
const JUMP: [f64; 2] = [100.0, 1000.0];

#[derive(Clone, Debug)]
struct Offset {
    bias: V6,
    sum: V6,
    left: usize,
    over: usize,
}

impl Offset {
    fn new(dt: f64) -> Offset {
        Offset { bias: V6::zeros(), sum: V6::zeros(), left: 0, over: (TARE / dt).round() as usize }
    }

    fn take(&mut self) {
        self.sum = V6::zeros();
        self.left = self.over;
    }

    fn step(&mut self, w: &V6) {
        if self.left > 0 {
            self.sum += w;
            self.left -= 1;
            if self.left == 0 {
                self.bias = self.sum / self.over as f64;
            }
        }
    }
}

/// Force and torque of the surroundings on the tool, about T and along its axes, from a sensor in the wrist of any arm.
#[derive(Clone, Debug)]
pub struct Wrist {
    /// in the base, m/s^2
    pub gravity: [f64; 3],
    sensor: Pose,
    hand: Body,
    all: Body,
    offset: Offset,
    speed: Rate,
    last: Option<V6>,
    dt: f64,
    smooth: LowPass<6>,
}

fn body(p: &Payload) -> Body {
    Body::new(p.mass, p.com, p.inertia)
}

fn six(f: &V3, n: &V3) -> V6 {
    V6::new(f.x, f.y, f.z, n.x, n.y, n.z)
}

impl Wrist {
    /// `sensor` and `hand`, which is all that hangs on it, in T.
    pub fn new(period: f64, sensor: Pose, hand: Payload) -> Wrist {
        Wrist {
            gravity: [0.0, 0.0, -GRAVITY],
            sensor,
            hand: body(&hand),
            all: body(&hand),
            offset: Offset::new(period),
            speed: Rate::new(period),
            last: None,
            dt: period,
            smooth: LowPass::new((0.2 / period).min(100.0), period),
        }
    }

    pub fn carry(&mut self, part: Option<Payload>) {
        self.all = part.map_or(self.hand, |p| self.hand.join(&body(&p)));
    }

    /// Averages the next 0.1 s, which must be free air. Until then the wrench reads zero.
    pub fn tare(&mut self) {
        self.forget();
        self.offset.take();
    }

    fn forget(&mut self) {
        (self.speed, self.last) = (Rate::new(self.dt), None);
        self.smooth.restart();
    }

    /// Speed and acceleration of the sensor, axes of the base.
    fn motion(&mut self, s: &Pose, given: Option<[f64; 6]>) -> (V6, V6) {
        let made = self.speed.step(s);
        let Some(twist) = given.or(made).map(V6::from) else { return (V6::zeros(), V6::zeros()) };
        let last = self.last.replace(twist).unwrap_or(twist);
        (twist, (twist - last) / self.dt)
    }

    pub fn taring(&self) -> bool {
        self.offset.left > 0
    }

    /// `raw` is the load on the sensor along its axes: hanging still it is the weight of the hand. With a number missing there
    /// is no wrench.
    pub fn step(&mut self, tool: &Pose, twist: Option<&[f64; 6]>, raw: &[f64; 6]) -> [f64; 6] {
        if !tool.to_array().iter().chain(twist.into_iter().flatten()).chain(raw).all(|x| x.is_finite()) {
            self.forget();
            return [f64::NAN; 6];
        }
        let s = *tool * self.sensor;
        let given = twist.map(|v| carried(v, tool.rotate(self.sensor.p)));
        let (mut twist, mut a) = self.motion(&s, given);
        if a.fixed_rows::<3>(0).norm() > JUMP[0] || a.fixed_rows::<3>(3).norm() > JUMP[1] {
            self.forget();
            (twist, a) = self.motion(&s, given);
        }
        let (o, all, rt) = (V3::from(s.p), self.all.moved(tool), mat3(&s).transpose());
        let part = |w: V3, dw: V3, a: V3| {
            let (f, n) = push(&all, &o, &Motion { w, dw, a });
            six(&(rt * f), &(rt * n))
        };
        let z = V3::zeros();
        let weight = part(z, z, -V3::from(self.gravity));
        let pull = part(twist.fixed_rows::<3>(3).into(), a.fixed_rows::<3>(3).into(), a.fixed_rows::<3>(0).into());
        let w = V6::from(*raw) + weight + V6::from(self.smooth.step(&pull.into()));
        if self.taring() {
            self.offset.step(&w);
            return [0.0; 6];
        }
        self.sensor.wrench((w - self.offset.bias).into())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Strain {
    wrench: LowPass<6>,
    pose: LowPass<7>,
    offset: Offset,
    qd: Option<V7>,
}

impl Strain {
    pub fn new() -> Strain {
        Strain { wrench: LowPass::new(CUTOFF, DT_CTRL), pose: LowPass::new(CUTOFF, DT_CTRL), offset: Offset::new(DT_CTRL), qd: None }
    }

    pub fn take_bias(&mut self) {
        self.offset.take();
    }

    pub fn restart(&mut self) {
        self.wrench.restart();
        self.pose.restart();
        self.qd = None;
    }

    pub fn step(&mut self, model: &Model, k: &Kin, distal: &Body, qd: &V7, raw: &[f64; 6]) -> (V6, V6) {
        let qdd = self.qd.map_or(V7::zeros(), |last| (qd - last) / DT_CTRL);
        self.qd = Some(*qd);
        let l7 = frame7(k);
        let s = l7 * model.ft;
        let o = V3::from(s.p);
        let (f, n) = push(&distal.moved(&l7), &o, &k.motion(&o, qd, &qdd));
        let rt = mat3(&s).transpose();
        let (f, n) = (rt * f, rt * n);
        let w = from_raw(raw);
        let w = V6::new(w[0] + f.x, w[1] + f.y, w[2] + f.z, w[3] + n.x, w[4] + n.y, w[5] + n.z);
        self.offset.step(&w);
        let slow = V6::from(self.wrench.step(&w.into()));
        (w - self.offset.bias, slow - self.offset.bias)
    }

    pub fn delay(&mut self, tool: &Pose) -> Pose {
        self.pose.pose(tool)
    }
}
