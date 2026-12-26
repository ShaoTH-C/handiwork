use hw_skill::search::Blind;
use hw_skill::PartKind;
use hw_types::{CMD_LEN, SENSE_LEN, TEL_LEN};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;

mod arm;
mod feel;
mod laws;
mod solo;

const JOBS: [(&str, &str); 4] = [
    ("board", include_str!("../../../jobs/board.json")),
    ("insert", include_str!("../../../jobs/insert.json")),
    ("mesh", include_str!("../../../jobs/mesh.json")),
    ("thread", include_str!("../../../jobs/thread.json")),
];

fn wrong(s: String) -> PyErr {
    PyValueError::new_err(s)
}

fn array<'py>(py: Python<'py>, x: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    py.import("numpy")?.call_method1("array", (x.to_vec(),))
}

/// Scene spec and arm model in, (MJCF, manifest) out. Without a model the scene stands on a bare table.
#[pyfunction]
#[pyo3(signature = (spec_json, world=hw_scene::PLAIN))]
fn build(spec_json: &str, world: &str) -> PyResult<(String, String)> {
    let s = hw_scene::build(spec_json, world).map_err(PyValueError::new_err)?;
    Ok((s.mjcf, s.manifest_json))
}

/// Fastest way along the joint positions in `path`, at rest at both ends: t, q, qd and qdd every millisecond.
///
/// A spline goes through every point, so noise on them turns into acceleration: 50 points along a move do not mind 0.1 mrad,
/// 1000 points do not even take joint angles that were rounded to 0.01 mrad. A ValueError says so when the move had to be
/// slowed down for it.
#[pyfunction]
fn toppra<'py>(py: Python<'py>, path: Vec<[f64; 7]>, vmax: [f64; 7], amax: [f64; 7]) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if !path.iter().flatten().chain(&vmax).chain(&amax).all(|x| x.is_finite()) {
        return Err(PyValueError::new_err("path, vmax and amax have to be finite numbers"));
    }
    let j = hw_plan::toppra(&path, &vmax, &amax).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let np = py.import("numpy")?;
    let t: Vec<f64> = (0..j.q.len()).map(|i| j.dt * i as f64).collect();
    let mut out = vec![array(py, &t)?];
    for x in [j.q, j.qd, j.qdd] {
        out.push(np.call_method1("array", (x,))?);
    }
    Ok(out)
}

/// 1 for every goal of the manifest that the true poses meet; `truth` is rows of id, x y z and quaternion, flat.
#[pyfunction]
fn judge(manifest_json: &str, truth: Vec<f64>) -> PyResult<Vec<f64>> {
    hw_skill::judge(manifest_json, &truth).map_err(wrong)
}

/// True poses in, what a camera makes of them out: an error that stays until it looks again, and noise.
#[pyclass(module = "handiwork")]
struct Camera(hw_skill::Camera);

#[pymethods]
impl Camera {
    #[new]
    fn new(manifest_json: &str, error_band: f64, seed: u64) -> Self {
        Camera(hw_skill::Camera::new(manifest_json, error_band, seed))
    }

    fn relook(&mut self) {
        self.0.relook();
    }

    /// Rows of id, x y z and quaternion, flat, in and out.
    fn observe(&mut self, truth: Vec<f64>) -> Vec<f64> {
        self.0.observe(&truth)
    }
}

/// The whole controller, for a host of your own: senses in, torques out, once a millisecond.
///
/// Force and torque have the sign of a MuJoCo sensor, what the arm does to the hand. That is the opposite of what `Wrist`
/// takes. For a simulation the engine adds noise of its own, 0.05 N and 2 mNm in every sample: with a real sensor
/// `set_option("ft_noise", 0)`.
#[pyclass(module = "handiwork", unsendable)]
struct Engine(hw_skill::Engine);

type Belief = ([f64; 2], f64, usize, usize, Vec<f32>);

#[pymethods]
impl Engine {
    #[new]
    fn new(arm_json: &str, manifest_json: &str, job_json: &str, seed: u64) -> PyResult<Self> {
        hw_skill::Engine::new(arm_json, manifest_json, job_json, seed).map(Engine).map_err(PyValueError::new_err)
    }

    /// t, q, qd, opening of the gripper, force and torque at the wrist (22 numbers) to seven torques, the opening
    /// wanted, the force allowed for it, and 1 while the camera should look again.
    fn tick(&mut self, sense: [f64; SENSE_LEN]) -> [f64; CMD_LEN] {
        self.0.tick(&sense)
    }

    /// A frame of the camera: rows of id, x y z and quaternion, flat.
    fn observe(&mut self, obs: Vec<f64>) {
        self.0.observe(&obs);
    }

    fn telemetry(&self) -> Vec<f64> {
        let mut t = [0.0; TEL_LEN];
        self.0.telemetry(&mut t);
        t.to_vec()
    }

    /// origin, cell, nx, ny, row-major data
    fn belief(&self) -> Belief {
        let b = self.0.belief();
        (b.origin, b.cell, b.nx, b.ny, b.data)
    }

    /// JSON: `status` is running, success or failure.
    fn tree(&self) -> String {
        self.0.tree()
    }

    /// JSON list of what happened since the last call.
    fn drain_events(&mut self) -> String {
        self.0.drain_events()
    }

    fn set_goals(&mut self, job_json: &str) -> PyResult<()> {
        self.0.set_goals(job_json).map_err(PyValueError::new_err)
    }

    fn set_option(&mut self, key: &str, value: f64) -> PyResult<()> {
        self.0.set_option(key, value).map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PANDA_XML", include_str!("../../../assets/panda/panda.xml"))?;
    m.add("ARM_JSON", arm::PANDA)?;
    m.add("JOBS", BTreeMap::from(JOBS))?;
    let blind = |kind| {
        let [s, l] = Blind::usual(kind)
            .map(|b| BTreeMap::from([("lean", b.lean), ("ahead", f64::from(b.ahead)), ("pitch", b.pitch), ("speed", b.speed)]));
        BTreeMap::from([("spiral", s), ("lissajous", l)])
    };
    m.add("BLIND", BTreeMap::from([("insert", blind(PartKind::Peg)), ("mesh", blind(PartKind::Gear)), ("thread", blind(PartKind::Nut))]))?;
    m.add_class::<arm::Arm>()?;
    m.add_class::<Camera>()?;
    m.add_class::<feel::Feel>()?;
    m.add_class::<Engine>()?;
    m.add_class::<laws::Impedance>()?;
    m.add_class::<laws::Admittance>()?;
    m.add_class::<laws::Wrist>()?;
    m.add_class::<laws::Observer>()?;
    m.add_class::<solo::Solo>()?;
    m.add_function(wrap_pyfunction!(feel::as_pose, m)?)?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(toppra, m)?)?;
    m.add_function(wrap_pyfunction!(judge, m)?)
}
