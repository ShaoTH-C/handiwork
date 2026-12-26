use hw_skill::belief::BeliefView;
use hw_skill::contact::{Rim, Touch};
use hw_skill::feel::{self, Feel as Search};
use hw_skill::search::{Blind, Strategy, LEAN};
use hw_skill::PartKind;
use hw_types::{v3, Pose};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[derive(FromPyObject)]
enum Sigma {
    Round(f64),
    Axes([f64; 2]),
}

const SHAPES: &str = "a pose is x y z and a quaternion with w first, a 4 x 4 matrix, or x y z and a rotation vector";

fn finite(a: &[f64]) -> PyResult<()> {
    if a.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("{SHAPES}, and all of it finite")))
    }
}

pub fn pose(x: &Bound<PyAny>) -> PyResult<Pose> {
    let p = if let Ok(a) = x.extract::<[f64; 7]>() {
        finite(&a)?;
        let n = (a[3] * a[3] + a[4] * a[4] + a[5] * a[5] + a[6] * a[6]).sqrt();
        if (n - 1.0).abs() > 0.01 {
            return Err(PyValueError::new_err(format!("{SHAPES}, not a quaternion of length {n:.3}")));
        }
        Pose::from(a)
    } else if let Ok(a) = x.extract::<[f64; 6]>() {
        finite(&a)?;
        Pose::from_rotvec([a[0], a[1], a[2]], [a[3], a[4], a[5]])
    } else {
        let rows: [[f64; 4]; 4] = match x.extract::<[f64; 16]>() {
            // 16 numbers in a row are column by column, like libfranka has them
            Ok(a) => std::array::from_fn(|i| std::array::from_fn(|j| a[i + 4 * j])),
            Err(_) => x.extract().map_err(|_| PyValueError::new_err(SHAPES))?,
        };
        finite(&rows.concat())?;
        let [a, b, c, d] = rows;
        let r = [a, b, c].map(|r| [r[0], r[1], r[2]]);
        let skew = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).any(|(i, j)| (v3::dot(r[i], r[j]) - f64::from(i == j)).abs() > 0.01);
        if skew || v3::dot(v3::cross(r[0], r[1]), r[2]) < 0.0 || d != [0.0, 0.0, 0.0, 1.0] {
            return Err(PyValueError::new_err(format!("{SHAPES}; this matrix is not a rotation and a shift, maybe it is transposed")));
        }
        Pose::from_matrix([a[3], b[3], c[3]], r)
    };
    Ok(p)
}

/// x, y and p[y, x]
pub fn grid<'py>(py: Python<'py>, v: &BeliefView) -> PyResult<[Bound<'py, PyAny>; 3]> {
    let np = py.import("numpy")?;
    let sum: f32 = v.data.iter().sum();
    let raw: Vec<u8> = v.data.iter().flat_map(|p| (p / sum).to_le_bytes()).collect();
    let p = np.call_method1("frombuffer", (PyBytes::new(py, &raw), "<f4"))?.call_method1("reshape", (v.ny, v.nx))?;
    let axis = |o: f64, n: usize| np.call_method1("array", ((0..n).map(|i| o + v.cell * i as f64).collect::<Vec<_>>(),));
    Ok([axis(v.origin[0], v.nx)?, axis(v.origin[1], v.ny)?, p])
}

/// Any of the three ways to write a pose, as x y z and a quaternion with w first.
#[pyfunction(name = "pose")]
pub fn as_pose(x: &Bound<PyAny>) -> PyResult<[f64; 7]> {
    Ok(pose(x)?.to_array())
}

/// Finds a hole by pressing the part on the face around it and rolling a small lean.
///
/// `disc` is the radius of the peg and `opening` that of the hole, which lies within +-`band` of `centre` on both axes.
/// With `bore` it is the part that has the opening, like a gear for a shaft. `offset_sigma` says how well the tip is known
/// in the hand, for both axes or one by one, and `room` how far it may stray before the faces no longer lie on each other.
/// `dt` is the period of your control loop. Metres and radians, seen from the face: z points out of it and is zero where
/// the upright part first touched.
#[pyclass(module = "handiwork")]
pub struct Feel {
    search: Search,
    /// ms
    period: u32,
}

#[pymethods]
impl Feel {
    /// N, along the axis while searching
    #[classattr]
    const PRESS: f64 = feel::PRESS;
    /// rad
    #[classattr]
    const LEAN: f64 = LEAN;

    #[new]
    #[pyo3(
        signature = (disc, opening, band, *, bore=false, strategy="belief", centre=[0.0; 2], offset_sigma=Sigma::Round(5e-4), room=0.03, start=None, dt=1e-3),
        text_signature = "(disc, opening, band, *, bore=False, strategy='belief', centre=(0, 0), offset_sigma=0.0005, room=0.03, start=None, dt=0.001)"
    )]
    fn new(
        disc: f64,
        opening: f64,
        band: f64,
        bore: bool,
        strategy: &str,
        centre: [f64; 2],
        offset_sigma: Sigma,
        room: f64,
        start: Option<[f64; 2]>,
        dt: f64,
    ) -> PyResult<Self> {
        let wrong = |s: String| Err(PyValueError::new_err(s));
        if !(disc > 0.0 && opening > disc && opening < 0.2) {
            return wrong(format!("disc = {disc} and opening = {opening}: two radii in metres, the opening is the larger one"));
        }
        if !(band > 0.0 && band <= 0.03) {
            return wrong(format!("band = {band}: metres, at most 0.03"));
        }
        let period = (1e3 * dt).round();
        if !(1.0..=10.0).contains(&period) || (1e3 * dt - period).abs() > 1e-6 {
            return wrong(format!("dt = {dt}: seconds, a whole number of milliseconds up to 0.01"));
        }
        let kind = if bore { PartKind::Gear } else { PartKind::Peg };
        let Some(strategy) = Strategy::named(strategy, Blind::usual(kind)) else {
            return wrong(format!("strategy = {strategy:?}: belief, spiral or lissajous"));
        };
        let [sx, sy] = match offset_sigma {
            Sigma::Round(s) => [s; 2],
            Sigma::Axes(s) => s,
        };
        let rim = Rim { disc, open: opening, bore };
        let f = Search::new(strategy, rim, centre, band, [sx * sx, 0.0, sy * sy], [room.min(0.05); 2]);
        let search = match start {
            Some(xy) => f.from(xy),
            None => f,
        };
        Ok(Feel { search, period: period as u32 })
    }

    /// Call it in every period while the part is pressed on the face with `PRESS`: the pose of its tip, z out of the
    /// face, and force and moment of the face on the part about the tip. Back comes x, y to put the tip at and the lean:
    /// turn the part by the rotation vector (-lean_y, lean_x, 0). `late` is the tip at the time the wrench belongs to,
    /// for a wrench that comes through a filter.
    #[pyo3(signature = (tip, wrench, late=None))]
    fn update(&mut self, tip: &Bound<PyAny>, wrench: [f64; 6], late: Option<&Bound<PyAny>>) -> PyResult<(f64, f64, f64, f64)> {
        let now = pose(tip)?;
        let then = late.map_or(Ok(now), pose)?;
        if !now.to_array().iter().chain(&then.to_array()).chain(&wrench).all(|x| x.is_finite()) {
            return Err(PyValueError::new_err("pose or wrench is not finite"));
        }
        let mut a = self.search.update(&now, &then, &wrench);
        for _ in 1..self.period {
            a = self.search.update(&now, &then, &wrench);
        }
        Ok((a.xy[0], a.xy[1], a.lean[0], a.lean[1]))
    }

    /// Tell it where the part went in, once it stands upright in the hole: nothing measures the place better.
    fn inside(&mut self, xy: [f64; 2]) {
        self.search.inside(xy);
    }

    /// The part has dropped into the hole. Now make the arm soft sideways, turn the part upright and push.
    #[getter]
    fn caught(&self) -> bool {
        self.search.caught()
    }

    /// x, y at which the tip fits, as the arm sees its tip.
    #[getter]
    fn position(&self) -> (f64, f64) {
        self.search.estimate().mean.into()
    }

    /// Standard deviation of `position` along its worse direction.
    #[getter]
    fn sigma(&self) -> f64 {
        self.search.estimate().sigma
    }

    /// The tip as it is minus the tip as the arm sees it.
    #[getter]
    fn offset(&self) -> (f64, f64) {
        self.search.estimate().offset.into()
    }

    /// What the last reading touched: "solid" face, or the "cusp" where the rims cross.
    #[getter]
    fn touch(&self) -> Option<&'static str> {
        self.search.touch().map(|t| match t {
            Touch::Solid => "solid",
            Touch::Cusp => "cusp",
        })
    }

    /// Turns of the lean so far.
    #[getter]
    fn rolls(&self) -> u32 {
        self.search.rolls()
    }

    /// x, y and p[y, x], the chance that the middle of the hole lies in a cell.
    fn grid<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        Ok(grid(py, &self.search.view())?.into())
    }

    fn __repr__(&self) -> String {
        let e = self.search.estimate();
        let [x, y] = e.mean.map(|v| v * 1e3);
        let caught = if self.search.caught() { "caught" } else { "searching" };
        format!("<Feel {caught}: x {x:.2}, y {y:.2} mm, sigma {:.2} mm>", e.sigma * 1e3)
    }
}
