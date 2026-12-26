use crate::feel::pose as at;
use crate::solo::{setpoint, six};
use crate::{array, wrong};
use hw_types::{v3, Payload, Pose};
use pyo3::exceptions::PyRuntimeWarning;
use pyo3::prelude::*;
use std::ffi::CString;

#[derive(FromPyObject)]
enum Heavy {
    Full([[f64; 6]; 6]),
    Axes([f64; 6]),
}

#[derive(FromPyObject)]
enum Solid {
    Full([[f64; 3]; 3]),
    Axes([f64; 3]),
}

fn seconds(period: f64) -> PyResult<f64> {
    if (5e-4..=0.01).contains(&period) {
        Ok(period)
    } else {
        Err(wrong(format!("period = {period}: seconds between two calls, from 0.0005 to 0.01")))
    }
}

/// The tool, and whether a skill begins with this command.
fn tool(state: &Bound<PyAny>, command: &Bound<PyAny>) -> PyResult<(hw_arm::Tool, bool)> {
    let twist: Option<Bound<PyAny>> = state.getattr("twist")?.extract()?;
    let (raw, zero) = (six(&state.getattr("wrench")?, "State.wrench")?, six(&command.getattr("zero")?, "Command.zero")?);
    let tool = hw_arm::Tool {
        pose: at(&state.getattr("pose")?)?,
        twist: twist.map(|x| six(&x, "State.twist")).transpose()?,
        wrench: std::array::from_fn(|i| raw[i] - zero[i]),
    };
    Ok((tool, command.getattr("first")?.extract()?))
}

/// Something else has moved the tool since a law saw it or sent it there. The skills give up at 10 mm and 6 degrees.
fn elsewhere(past: Option<Pose>, now: &Pose) -> bool {
    past.is_some_and(|at| v3::norm(v3::sub(now.p, at.p)) > 0.015 || v3::norm(at.rot_error(now)) > 0.15)
}

fn payload(mass: f64, com: [f64; 3], inertia: Option<Solid>) -> PyResult<Payload> {
    if !(0.0..=100.0).contains(&mass) || com.iter().any(|x| !(-1.0..1.0).contains(x)) {
        return Err(wrong(format!("mass = {mass} kg and com = {com:?} m, seen from the tool")));
    }
    let inertia = match inertia {
        None => [0.0; 6],
        Some(Solid::Axes([x, y, z])) => [x, y, z, 0.0, 0.0, 0.0],
        Some(Solid::Full([a, b, c])) => [a[0], b[1], c[2], a[1], a[2], b[2]],
    };
    Ok(Payload { mass, com, inertia })
}

/// Follows a `Command` with an arm that takes torques:
///
///     law = hw.Impedance(period)
///     inertia = np.linalg.inv(J @ np.linalg.solve(M, J.T))
///     tau = J.T @ law.wrench(state, command, inertia) + coriolis + gravity
///
/// J is the 6 x n jacobian of the tool, linear rows first, along the axes of the base, and M the mass matrix of the joints.
/// `gravity` holds up arm, hand and, while `command.holding`, the part; leave it out if your arm does that by itself.
/// `state.twist` is J @ qd: one made from poses comes too late to damp. `period` is that of these calls and may be shorter
/// than the one of the skill. The law begins again with every skill, and when something else has moved the arm.
///
/// A light arm shakes when the stiffness is too high for the period. The law asks for less then, and a RuntimeWarning says so
/// once.
#[pyclass(module = "handiwork")]
pub struct Impedance {
    law: hw_arm::Impedance,
    period: f64,
    past: Option<Pose>,
    warned: bool,
}

#[pymethods]
impl Impedance {
    #[new]
    #[pyo3(signature = (period=1e-3))]
    fn new(period: f64) -> PyResult<Self> {
        let period = seconds(period)?;
        Ok(Impedance { law: hw_arm::Impedance::new(period), period, past: None, warned: false })
    }

    /// Force and torque to make at the tool, along the axes of the base. `inertia` is what the arm feels like at the tool, and
    /// makes the damping; its diagonal does, too: three masses in kg and three moments of inertia in kg m^2.
    fn wrench<'py>(
        &mut self,
        state: &Bound<'py, PyAny>,
        command: &Bound<'py, PyAny>,
        inertia: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = match inertia.extract::<Heavy>() {
            Ok(Heavy::Full(m)) => m,
            Ok(Heavy::Axes(d)) => std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] } else { 0.0 })),
            Err(_) => return Err(wrong("inertia: 6 x 6, or the six numbers of its diagonal".into())),
        };
        let (now, first) = tool(state, command)?;
        if now.twist.is_none() {
            return Err(wrong("Impedance needs State.twist: J @ qd, along the axes of the base, m/s and then rad/s".into()));
        }
        if first || elsewhere(self.past, &now.pose) {
            self.reset();
        }
        self.past = Some(now.pose);
        let (py, t) = (state.py(), setpoint(command)?);
        let out = self.law.wrench(&now, &t, &m);
        if let Some((i, k)) = self.law.softened().filter(|_| !self.warned) {
            self.warned = true;
            let (of, axis) = (if i < 3 { "N/m along" } else { "Nm/rad about" }, ["x", "y", "z"][i % 3]);
            let s = format!(
                "the arm is too light for {:.0} {of} {axis} of the mate at a period of {} s and gets {k:.0}. A shorter period \
                 helps, in a simulation an `armature` for the joints",
                t.stiffness[i], self.period
            );
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &CString::new(s)?, 1)?;
        }
        array(py, &out)
    }

    /// Begin again, it does that by itself with every skill.
    fn reset(&mut self) {
        self.law = hw_arm::Impedance::new(self.period);
        self.past = None;
    }
}

/// Follows a `Command` with an arm that takes poses:
///
///     law = hw.Admittance(period)
///     x = law.pose(state, command)            # the next target of servoL, or of a position controller
///
/// A mass that is not there moves by the law of `Impedance`, and the tool goes where it went. `mass` in kg and `inertia` in
/// kg m^2 are the same along all axes: more is calmer on a hard face, less gives way sooner. `damping` in N s/m brakes the
/// axis that presses while the face pushes back; if not given it is 0 up to a period of 2 ms and grows from there. The law
/// begins again from where the tool is with every skill, and when the tool is more than 15 mm or 0.15 rad from where it was
/// sent.
#[pyclass(module = "handiwork")]
pub struct Admittance {
    law: hw_arm::Admittance,
    past: Option<Pose>,
}

#[pymethods]
impl Admittance {
    #[new]
    #[pyo3(signature = (period, mass=20.0, inertia=1.0, damping=None))]
    fn new(period: f64, mass: f64, inertia: f64, damping: Option<f64>) -> PyResult<Self> {
        if !(mass > 0.0 && inertia > 0.0) {
            return Err(wrong(format!("mass = {mass} and inertia = {inertia}: kg and kg m^2, more than 0")));
        }
        let mut law = hw_arm::Admittance::new(seconds(period)?, mass, inertia);
        if let Some(d) = damping {
            if !(d >= 0.0 && d.is_finite()) {
                return Err(wrong(format!("damping = {d}: N s/m, 0 or more")));
            }
            law.damping = d;
        }
        Ok(Admittance { law, past: None })
    }

    /// Once per period: where the tool has to be at its end, as x y z and a quaternion with w first.
    fn pose<'py>(&mut self, state: &Bound<'py, PyAny>, command: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (now, first) = tool(state, command)?;
        if first || elsewhere(self.past, &now.pose) {
            self.reset();
        }
        let to = self.law.pose(&now, &setpoint(command)?);
        self.past = Some(to);
        array(state.py(), &to.to_array())
    }

    /// Velocity that goes with the last pose, along the axes of the base.
    #[getter]
    fn twist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        array(py, &self.law.twist())
    }

    /// Begin again from where the tool is, it does that by itself with every skill.
    fn reset(&mut self) {
        self.law.reset();
        self.past = None;
    }
}

/// Makes `State.wrench` out of what a force/torque sensor in the wrist reads: takes out its offset and the weight and the
/// inertia of all that hangs on it, and moves the rest to the tool.
///
///     wrist = hw.Wrist(mass=0.73, com=[0, 0, -0.07], sensor=[0, 0, -0.1034, 1, 0, 0, 0], period=0.002)
///     wrist.tare()                                        # touches nothing for 0.1 s
///     state = hw.State(pose, wrist.wrench(raw, pose))     # once per period
///     wrist.carry(0.095, com=[0, 0, 0.015])               # in `write`, by command.holding, else wrist.carry(0)
///
/// `mass` and `com` are those of the hand with the fingers, `sensor` is the pose of the sensor, both seen from the tool:
/// what is on the side of the arm has a negative z. `inertia` is about `com` in kg m^2, three numbers or 3 x 3: without it a
/// hand of 0.7 kg leaves 3 to 8 mNm in the wrench while the lean rolls.
#[pyclass(module = "handiwork")]
pub struct Wrist(hw_arm::Wrist);

#[pymethods]
impl Wrist {
    #[new]
    #[pyo3(
        signature = (mass, com, sensor=None, *, inertia=None, period=1e-3, gravity=[0.0, 0.0, -9.81]),
        text_signature = "(mass, com, sensor=None, *, inertia=None, period=0.001, gravity=(0, 0, -9.81))"
    )]
    fn new(
        mass: f64,
        com: [f64; 3],
        sensor: Option<&Bound<PyAny>>,
        inertia: Option<Solid>,
        period: f64,
        gravity: [f64; 3],
    ) -> PyResult<Self> {
        let sensor = sensor.map_or(Ok(Pose::IDENTITY), at)?;
        let mut w = hw_arm::Wrist::new(seconds(period)?, sensor, payload(mass, com, inertia)?);
        w.gravity = gravity;
        Ok(Wrist(w))
    }

    /// Once per period. `raw` is force and torque that the sensor carries, along its axes: with the hand hanging still that
    /// is the weight, downwards. A sensor that is faster than the period gives the mean over it, single samples of a hand
    /// that shakes do not. `pose` and `twist` are those of the tool in the base, as in `State`.
    #[pyo3(signature = (raw, pose, twist=None))]
    fn wrench<'py>(
        &mut self,
        raw: &Bound<'py, PyAny>,
        pose: &Bound<'py, PyAny>,
        twist: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let twist = twist.map(|x| six(x, "twist")).transpose()?;
        array(raw.py(), &self.0.step(&at(pose)?, twist.as_ref(), &six(raw, "raw")?))
    }

    /// The part in the hand, seen from the tool; `carry(0)` when it is gone.
    #[pyo3(signature = (mass, com=[0.0; 3], inertia=None))]
    fn carry(&mut self, mass: f64, com: [f64; 3], inertia: Option<Solid>) -> PyResult<()> {
        let p = payload(mass, com, inertia)?;
        self.0.carry((mass > 0.0).then_some(p));
        Ok(())
    }

    /// Take the mean of the next 0.1 s as the offset of the sensor. The hand must touch nothing meanwhile, and the wrench
    /// reads zero.
    fn tare(&mut self) {
        self.0.tare();
    }

    /// As long as `tare` takes its mean.
    #[getter]
    fn taring(&self) -> bool {
        self.0.taring()
    }
}

/// Makes `State.wrench` for an arm without a sensor in the wrist, out of the torques of its motors and its momentum:
///
///     observer = hw.Observer(7, period=0.001)
///     observer.step(M, gravity + coriolis + friction, qd, tau)    # once per period
///     state = hw.State(pose, observer.wrench(J))                  # J of the tool along the axes of the tool
///
/// Hand and part belong into `M` and `gravity`. What it says is 1 / `gain` seconds late.
#[pyclass(module = "handiwork")]
pub struct Observer {
    of: hw_arm::Observer,
    joints: usize,
}

impl Observer {
    fn flat(&self, rows: &[Vec<f64>], n: usize, what: &str) -> PyResult<Vec<f64>> {
        if rows.len() == n && rows.iter().all(|r| r.len() == self.joints && r.iter().all(|x| x.is_finite())) {
            Ok(rows.concat())
        } else {
            Err(wrong(format!("{what}: expected {n} x {} finite numbers", self.joints)))
        }
    }
}

#[pymethods]
impl Observer {
    #[new]
    #[pyo3(signature = (joints=7, *, period=1e-3, gain=30.0))]
    fn new(joints: usize, period: f64, gain: f64) -> PyResult<Self> {
        let period = seconds(period)?;
        if !(1..=20).contains(&joints) {
            return Err(wrong(format!("joints = {joints}: from 1 to 20")));
        }
        if !(gain > 0.0 && gain * period <= 0.5) {
            let most = 0.5 / period;
            return Err(wrong(format!("gain = {gain}: 1/s, more than 0 and at most half of 1 / period, here {most:.0}")));
        }
        Ok(Observer { of: hw_arm::Observer::new(joints, period, gain), joints })
    }

    /// Once per period: the mass matrix, the torques against gravity, Coriolis forces and friction, and the joint speeds, all
    /// of them now, and the torques the motors made since the last call.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        mass: Vec<Vec<f64>>,
        bias: Vec<f64>,
        qd: Vec<f64>,
        tau: Vec<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = self.flat(&mass, self.joints, "mass")?;
        if [&bias, &qd, &tau].iter().any(|x| x.len() != self.joints || !x.iter().all(|x| x.is_finite())) {
            return Err(wrong(format!("bias, qd and tau: expected {} finite numbers each", self.joints)));
        }
        array(py, self.of.step(&m, &bias, &qd, &tau))
    }

    /// Force and torque that explain them, at the point of `jacobian` and along its axes; its first three rows are linear.
    fn wrench<'py>(&self, py: Python<'py>, jacobian: Vec<Vec<f64>>) -> PyResult<Bound<'py, PyAny>> {
        array(py, &self.of.wrench(&self.flat(&jacobian, 6, "jacobian")?))
    }

    /// After the mass of the arm changed, because the hand took a part.
    fn rebase(&mut self) {
        self.of.rebase();
    }
}
