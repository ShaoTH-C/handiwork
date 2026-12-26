use hw_types::{Payload, Pose, Sense, Setpoint, TaskSetpoint, SENSE_LEN};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub const PANDA: &str = include_str!("../../../assets/panda/arm.json");

/// Hybrid force and impedance control of a 7-axis arm, by default the Panda.
#[pyclass(module = "handiwork")]
pub struct Arm {
    of: hw_arm::Arm,
    posture: Option<[f64; 7]>,
}

#[pymethods]
impl Arm {
    #[new]
    #[pyo3(signature = (arm_json=PANDA))]
    fn new(arm_json: &str) -> PyResult<Self> {
        let of = hw_arm::Arm::from_json(arm_json).map_err(PyValueError::new_err)?;
        Ok(Arm { of, posture: None })
    }

    /// Tool pose in W, [p, q].
    fn fk(&self, q: [f64; 7]) -> [f64; 7] {
        self.of.fk(&q).to_array()
    }

    fn ik(&self, target: [f64; 7], seed: [f64; 7], posture: [f64; 7]) -> PyResult<[f64; 7]> {
        self.of.ik(&Pose::from(target), &seed, &posture).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn jacobian(&self, q: [f64; 7]) -> [[f64; 7]; 6] {
        self.of.jacobian(&q)
    }

    fn mass_matrix(&self, q: [f64; 7]) -> [[f64; 7]; 7] {
        self.of.mass_matrix(&q)
    }

    fn bias(&self, q: [f64; 7], qd: [f64; 7]) -> [f64; 7] {
        self.of.bias(&q, &qd)
    }

    /// Held part in T; mass 0 clears it.
    #[pyo3(signature = (mass, com=[0.0; 3], inertia=[0.0; 6]))]
    fn set_payload(&mut self, mass: f64, com: [f64; 3], inertia: [f64; 6]) {
        self.of.set_payload((mass > 0.0).then_some(Payload { mass, com, inertia }));
    }

    fn bias_wrench(&mut self) {
        self.of.bias_wrench();
    }

    /// One period of 1 ms. `sense` is t, q, qd, gripper opening, force and torque, these two with the sign of a MuJoCo sensor,
    /// what the arm does to the hand: the opposite of `Wrist`. `setpoint` is a `Command`, or a dict or its JSON. Under a
    /// `Command` the arm stays near the joint positions it had with the first one.
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        sense: [f64; SENSE_LEN],
        setpoint: &Bound<'py, PyAny>,
    ) -> PyResult<([f64; 7], Bound<'py, PyDict>)> {
        let sense = Sense::from_array(&sense);
        let sp = if setpoint.hasattr("frame")? {
            let posture = *self.posture.get_or_insert(sense.q);
            Setpoint::Task(TaskSetpoint { posture, ..crate::solo::setpoint(setpoint)? })
        } else {
            let text: String = match setpoint.extract() {
                Ok(s) => s,
                Err(_) => py.import("json")?.call_method1("dumps", (setpoint,))?.extract()?,
            };
            serde_json::from_str(&text).map_err(|e| PyValueError::new_err(format!("setpoint: {e}")))?
        };
        let (tau, s) = self.of.update(&sense, &sp);
        let d = PyDict::new(py);
        d.set_item("tool", s.tool.to_array())?;
        d.set_item("tip_in_c", s.tip_in_c.to_array())?;
        d.set_item("tip_in_c_f", s.tip_in_c_f.to_array())?;
        d.set_item("tip_twist_c", s.tip_twist_c)?;
        d.set_item("w_ext_c", s.w_ext_c)?;
        d.set_item("residual", s.residual)?;
        d.set_item("pushed", s.pushed)?;
        d.set_item("sigma_min", s.sigma_min)?;
        d.set_item("saturated", s.saturated)?;
        Ok((tau, d))
    }
}
