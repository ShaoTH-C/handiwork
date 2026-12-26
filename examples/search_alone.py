"""`hw.Feel` alone, in a control loop of your own: here a 3 kg hand on a six-axis spring without any arm.

A 16 mm peg finds a hole with 0.05 mm of clearance per side that lies up to 5 mm from where it is expected, and goes in.
"""

import mujoco
import numpy as np

import handiwork as hw

R, CLEARANCE, DEPTH, BAND = 8e-3, 5e-5, 0.025, 5e-3
HOLE = np.random.default_rng(3).uniform(-BAND, BAND, 2)
SPEC = {
    "board": {"pose": [*HOLE, 0, 1, 0, 0, 0]},
    "fixtures": [{"name": "hole", "kind": "hole", "at": [0, 0], "radius": R, "clearance": CLEARANCE, "depth": DEPTH}],
    "parts": [{"name": "peg", "kind": "peg", "radius": R, "length": 0.06, "pose": [0, 0, 0.045, 1, 0, 0, 0]}],
}


class Robot:
    """Put the impedance controller and the wrist sensor of your arm here."""

    def __init__(self, mass=3.0):
        self.m = m = mujoco.MjModel.from_xml_string(hw.build(SPEC).xml)
        self.d = d = mujoco.MjData(m)
        self.peg, self.dof, self.mass = m.body("part_peg").id, m.joint("part_peg_j").dofadr[0], mass
        m.body_mass[self.peg], m.body_ipos[self.peg], m.body_inertia[self.peg] = mass, [0, 0, 0.12], [0.05, 0.05, 0.02]
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        self.tip = self.late = self.pose()
        self.wrench = np.zeros(6)

    def pose(self):
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = self.d.xmat[self.peg].reshape(3, 3), self.d.xpos[self.peg]
        return t

    def move(self, xy, lean, press, stiffness=1500.0, turning=100.0):
        """For 1 ms: hold the tip at `xy`, lean the peg, push it down. The sensor has a 40 Hz filter, `late` is the pose behind it."""
        d, i, target = self.d, self.dof, [*xy, 0]
        axis = [*lean, np.sqrt(1 - np.dot(lean, lean))]
        damping = 2 * np.sqrt(stiffness * self.mass)
        for _ in range(2):
            t = self.pose()
            r, p, v, w = t[:3, :3], t[:3, 3], d.qvel[i : i + 3], t[:3, :3] @ d.qvel[i + 3 : i + 6]
            force = stiffness * (target - p) - damping * v
            force[2] = self.mass * 9.81 - press - 400 * v[2]
            d.xfrc_applied[self.peg, :3] = force
            d.xfrc_applied[self.peg, 3:] = turning * np.cross(r[:, 2], axis) - 6 * w + np.cross(p - d.xipos[self.peg], force)
            mujoco.mj_step(self.m, d)
            contact = d.qfrc_constraint[i : i + 6]
            self.wrench += 0.118 * (np.concatenate([contact[:3], r @ contact[3:]]) - self.wrench)
            self.late = self.late + 0.118 * (self.pose() - self.late)
        self.tip = self.pose()


robot, feel = Robot(), hw.Feel(disc=R, opening=R + CLEARANCE, band=BAND)
while robot.wrench[2] < 0.9 * feel.PRESS:
    robot.move([0, 0], [0, 0], feel.PRESS)

face = np.eye(4)
face[2, 3] = -robot.tip[2, 3]
ms = 0
while not feel.caught:
    x, y, *lean = feel.update(face @ robot.tip, robot.wrench, face @ robot.late)
    robot.move([x, y], lean, feel.PRESS)
    ms += 1
print(f"caught after {ms / 1000:.2f} s, sigma {feel.sigma * 1e3:.2f} mm")

xy = robot.tip[:2, 3]
for ms in range(1500):  # upright, soft and with more force
    robot.move(xy, np.multiply(lean, max(0, 1 - ms / 300)), 8 if ms < 350 else 13, stiffness=200.0, turning=50.0)
    xy = xy + 0.04 * (robot.tip[:2, 3] - xy)
x, y, z = (face @ robot.tip)[:3, 3] * 1e3
print(f"{-z:.2f} mm deep at x {x:.2f}, y {y:.2f} mm, the hole is at x {HOLE[0] * 1e3:.2f}, y {HOLE[1] * 1e3:.2f} mm")
