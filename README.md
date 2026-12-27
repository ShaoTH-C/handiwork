# handiwork

**A force-guided search for tight mechanical fits.** A round peg can rest on a flat plate even when part of its face hangs over the hole. Tilting the peg and rotating the tilt moves the contact around its edge. The wrist torque changes when the contact crosses the rim. Handiwork uses those changes to estimate where the peg will fit.

The Rust controller exposes three assembly skills through Python. `insert` seats a peg, `mesh` engages a gear and `thread` turns a nut onto a bolt. The MuJoCo experiments below compare two search strategies for a 16 mm peg with 0.1 mm radial clearance.

![Rim contact](docs/method.svg)

*Figure 1. Two contact configurations.* In section (a), the lowest point of the peg rests on solid material. In plan view (b), the low edge projects into the opening. The rim supports the peg at one of two intersections. The lean direction **u** selects the upper one in this configuration. Tilt and clearance are exaggerated for clarity.

## Install

Build from the repository root with Python 3.11+, Rust 1.88+ and a native linker. The Python package uses NumPy and MuJoCo 4.2.0.

```sh
python -m pip install .
handiwork run insert --seed 1001 --clearance 0.1 --error 5 --json
```

The command runs a simulated Panda from pickup through insertion. The two distance flags use millimetres. The Python API below uses metres and starts with a simulated UR5e already holding the part.

## Use

```python
import handiwork as hw

robot = hw.UR5e("insert", clearance=1e-4)
done = hw.insert(
    robot,
    hw.Peg(radius=8e-3),
    hw.Hole(radius=8.1e-3, depth=25e-3),
    at=[0.483, -0.004, 0.038],
    error=5e-3,
    tip=robot.tip,
)
print(done)
if done.ok:
    print(done.at, done.sigma)
else:
    print(done.reason, done.events[-1])
```

`at` is the initial estimate of the hole mouth in the robot base frame. `error` bounds the uncertainty along each lateral axis. `tip` locates the peg face relative to the fingers. On success `done.at` returns the estimated hole pose and `done.sigma` describes the filter's lateral uncertainty. The simulator can also check the final part pose independently with `robot.judge()`.

| Integration | Entry point |
|---|---|
| Run a complete simulated job | `hw.run("insert", seed=1001)` or `hw.run("board", seed=1)` |
| Provide tool pose and wrench at each tick | `hw.Insert`, `hw.Mesh` and `hw.Thread` with [the robot adapter](docs/robot.md) |
| Inspect the search separately | `hw.Feel` in [search_alone.py](examples/search_alone.py) |
| Change the part geometry | [own_part.py](examples/own_part.py) and [the insertion job](jobs/insert.json) |
| Implement a simulated robot | [own_robot.py](examples/own_robot.py) |

## From wrist torque to a hole estimate

For a contact load expressed at the peg tip in the task frame, the axial force $F_z$ and bending moments $M_x,M_y$ give the centre of pressure

$$
c=\begin{bmatrix}-M_y/F_z \\ M_x/F_z\end{bmatrix}.
$$

The model compares this measurement with the support point predicted for each candidate hole centre $H$. Let $P$ be the peg centre, $r$ the peg radius, $R$ the hole radius and $d=\lVert H-P\rVert$. For an upright peg, $d \le R-r$ gives a geometric fit. Otherwise, the model first tests whether the low point $P+r\mathbf{u}$ is on solid material. If it lies inside the opening, the two rims intersect. In coordinates centred at $P$ with the first axis pointing toward $H$, the intersections are

$$
x=\frac{d^2+r^2-R^2}{2d},\qquad
y=\pm\sqrt{r^2-x^2}.
$$

The sign selects the point farther along the direction of the lean. [The contact model](crates/hw-skill/src/contact.rs) supplies predictions to a [grid filter](crates/hw-skill/src/belief.rs) that combines pressure location and tip height. Each candidate also carries an estimate of in-hand offset and face height. The nominal cell width is 0.25 mm, with up to 96 cells per side and a 2% outlier component in the observation model.

The controller normally rolls a 3° lean in 0.8 s. Once the lateral estimate is tight enough, it follows the estimated centre, straightens the peg and pushes toward the expected seat. A 5 N lateral probe checks that the part stays constrained before release. This provides a separate test for a part resting on the surface.

![Hole search](docs/search.svg)

*Figure 2. The first 800 ms of the [standalone search](examples/search_alone.py) in MuJoCo, with 0.05 mm radial clearance.* From 380 to 530 ms the lean direction rotates while the centre of pressure (a) barely moves. In that interval the estimated hole centre (b) shifts about 4 mm in the negative $x$ direction. The dotted lines mark the true coordinates.

## Paired insertion experiment

```sh
python bench/paired.py
```

[The experiment](bench/paired.py) pairs seeds 1001–1005 across two searches in the same Panda cell. The nominal board and part poses stay fixed. The simulated camera draws a uniform bias on each lateral axis, then adds Gaussian jitter with a standard deviation of 0.1 mm per reading. The bounds in the table and figure apply to the bias alone. Each job has a 90 s simulated limit, a 25 mm hole depth and 0.1 mm clearance per side. The spiral uses a 7° lean, a 2.4 mm pitch and a commanded speed of 12 mm/s. Both strategies share the insertion and seat checks.

![Insertion trials](docs/results.svg)

*Figure 3. MuJoCo insertion at friction coefficient 0.3.* Each point is the median of five successful trials. Panel (a) measures simulated time from the first recorded lateral motion after hover to completion. Panel (b) sums the lateral distances between successive tip positions during fitting. The lines connect the three measured camera bounds.

Each row below contains five trials per method. Values are ordered **contact belief / spiral**. The peak column gives the largest reported force magnitude across the five trials.

| Bias bound per axis (mm) | Friction | Median time (s) | Median lateral travel (mm) | Peak force (N) |
|---:|---:|---:|---:|---:|
| ±2.5 | 0.3 | 3.008 / 3.932 | 6.01 / 13.28 | 22.27 / 56.08 |
| ±5.0 | 0.3 | 3.291 / 4.041 | 11.13 / 16.27 | 16.32 / 28.81 |
| ±12.5 | 0.3 | 3.686 / 15.167 | 18.74 / 143.17 | 17.24 / 27.44 |
| ±5.0 | 1.0 | 6.191 / 7.287 | 12.31 / 24.94 | 55.43 / 37.80 |

All 40 simulated jobs met the ground-truth pose check and the controller reported success in all 40. The five seeds per condition support a comparison of these trajectories. They give little information about rare failures. At the widest camera bound the median lateral travel fell from 143.17 mm to 18.74 mm. At friction 1.0, the belief search finished sooner but produced the higher peak force.

## Limits and diagnostics

- The inference assumes circular rims and a known nominal fit. An unmodelled chamfer or a nearby hole of similar size can invalidate that interpretation. Inspect the selected target and the event trace when the scene is ambiguous.
- The jam detector assumes a friction coefficient of 0.3. A hard stop may trigger `overload`. The controller uses a filtered wrench, so a configured threshold does not bound instantaneous impact force.
- `hw.check` commands motion. Use the [simulated adapter checks](docs/robot.md) to verify frames, signs and timing. The controller and its diagnostics are research software. Hardware integration needs separate safeguards and application-specific validation.

## Tests and attribution

```sh
python -m pip install ".[test]"
python -m pytest -q python/tests
cargo test --release --locked
```

The optional KUKA example requires a local MuJoCo Menagerie checkout. The project code uses the [MIT license](LICENSE). Adapted Menagerie models retain the [Franka Panda notice and Apache 2.0 license](assets/panda/README.md) and the [UR5e and Robotiq 2F-85 notices and BSD licenses](python/handiwork/assets/ur5e/README.md).
