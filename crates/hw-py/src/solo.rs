use crate::feel::{grid, pose};
use hw_skill::solo::{Felt, Solo as Steps, Status, Want};
use hw_types::{v3, Pose, TaskSetpoint};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn six(x: &Bound<PyAny>, what: &str) -> PyResult<[f64; 6]> {
    let a: [f64; 6] = x.extract().map_err(|_| PyValueError::new_err(format!("{what}: expected 6 numbers")))?;
    if a.iter().all(|x| x.is_finite()) {
        Ok(a)
    } else {
        Err(PyValueError::new_err(format!("{what}: not a finite number in {a:?}")))
    }
}

/// One of the skills behind `Insert`, `Mesh` and `Thread`.
#[pyclass(module = "handiwork._core")]
pub struct Solo(Steps);

/// pose 7, twist 6, frame 7, tip 7, goal 7, stiffness 6, press, speed, grip, its force, holding, zero 6
fn command(w: &Want, tool: &Pose) -> Vec<f64> {
    let t = &w.task;
    let (press, mut goal, mut v) = (t.force_axis[2], t.pose_ref, t.twist_ref);
    if press {
        goal.p[2] = (t.frame.inv() * *tool * t.tip).p[2];
        v[2] = 0.0;
    }
    let at = t.frame * goal * t.tip.inv();
    let (vel, turn) = (t.frame.rotate([v[0], v[1], v[2]]), t.frame.rotate([v[3], v[4], v[5]]));
    let arm = v3::sub(at.p, t.frame.apply(goal.p));
    let vel = v3::add(vel, v3::cross(turn, arm));
    let mut out = Vec::with_capacity(51);
    out.extend(at.to_array());
    out.extend(vel);
    out.extend(turn);
    for p in [t.frame, t.tip, goal] {
        out.extend(p.to_array());
    }
    out.extend((0..6).map(|i| if t.force_axis[i] { 0.0 } else { t.stiffness[i] }));
    out.extend([if press { t.wrench_ref[2] } else { f64::NAN }, t.twist_ref[2].abs(), w.grip[0], w.grip[1], f64::from(w.holding)]);
    out.extend(w.zero);
    out
}

/// The same way back, for the control laws.
pub fn setpoint(c: &Bound<PyAny>) -> PyResult<TaskSetpoint> {
    let get = |name: &str| c.getattr(name);
    let (frame, tip, goal) = (pose(&get("frame")?)?, pose(&get("tip")?)?, pose(&get("goal")?)?);
    let twist: [f64; 6] = get("twist")?.extract()?;
    let press: Option<f64> = get("press")?.extract()?;
    let turn = [twist[3], twist[4], twist[5]];
    let arm = v3::sub(frame.apply(goal.p), (frame * goal * tip.inv()).p);
    let vel = frame.rotate_inv(v3::add([twist[0], twist[1], twist[2]], v3::cross(turn, arm)));
    let turn = frame.rotate_inv(turn);
    let mut twist_ref = [vel[0], vel[1], vel[2], turn[0], turn[1], turn[2]];
    let mut wrench_ref = [0.0; 6];
    if let Some(f) = press {
        twist_ref[2] = get("speed")?.extract()?;
        wrench_ref[2] = f;
    }
    Ok(TaskSetpoint {
        frame,
        tip,
        pose_ref: goal,
        twist_ref,
        force_axis: [false, false, press.is_some(), false, false, false],
        stiffness: get("stiffness")?.extract()?,
        zeta: [1.0; 6],
        wrench_ref,
        posture: [0.0; 7],
    })
}

#[pymethods]
impl Solo {
    #[new]
    fn new(spec_json: &str, period_ms: u32) -> PyResult<Self> {
        Steps::new(spec_json, period_ms).map(Solo).map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (tool, wrench, opening=None, twist=None, turn=None))]
    fn step(
        &mut self,
        tool: &Bound<PyAny>,
        wrench: &Bound<PyAny>,
        opening: Option<f64>,
        twist: Option<&Bound<PyAny>>,
        turn: Option<f64>,
    ) -> PyResult<Vec<f64>> {
        let felt = Felt {
            tool: pose(tool)?,
            twist: twist.map(|x| six(x, "State.twist")).transpose()?,
            wrench: six(wrench, "State.wrench")?,
            opening: opening.unwrap_or(f64::NAN),
            turn: turn.unwrap_or(f64::NAN),
        };
        Ok(command(&self.0.step(&felt), &felt.tool))
    }

    /// 0 running, 1 success, 2 failure
    #[getter]
    fn status(&self) -> u8 {
        match self.0.status() {
            Status::Running => 0,
            Status::Success => 1,
            Status::Failure => 2,
        }
    }

    /// JSON
    fn report(&self) -> String {
        self.0.report()
    }

    fn drain_events(&mut self) -> String {
        self.0.drain_events()
    }

    /// tip in the frame of the mate 7, force and torque about it 6, standard deviation of the mate
    fn state(&self) -> Vec<f64> {
        let s = self.0.state();
        let sigma = self.0.feel().map_or(f64::NAN, |f| f.mate().1);
        [&s.tip_in_c.to_array()[..], &s.w_ext_c, &[sigma]].concat()
    }

    fn grid<'py>(&self, py: Python<'py>) -> PyResult<Option<[Bound<'py, PyAny>; 3]>> {
        let v = self.0.belief();
        (v.nx > 0).then(|| grid(py, &v)).transpose()
    }
}
