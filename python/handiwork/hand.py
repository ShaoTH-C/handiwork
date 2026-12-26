"""A gripper without an arm, to try the skills and your numbers before a robot moves."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from . import _core
from .robot import Command, State
from .scene import scene_of
from .skills import hold
from .stage import NOISE, Stage, matrix

DT, STEPS = 1e-3, 2  # of the impedance, and of the physics in it
WORLD = Path(__file__).parent / "assets" / "hand.xml"


def inertia(m, d, bodies, at) -> np.ndarray:
    """6 x 6 of some bodies about the point `at`, axes of the world."""
    total = np.zeros((6, 6))
    for b in bodies:
        x, y, z = d.xipos[b] - at
        s, r = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), d.ximat[b].reshape(3, 3)
        i = r @ np.diag(m.body_inertia[b]) @ r.T
        total += np.block([[m.body_mass[b] * np.eye(3), -m.body_mass[b] * s], [m.body_mass[b] * s, i - m.body_mass[b] * s @ s]])
    return total


def about(r, six):
    """A 6 x 6 along other axes, turned by r."""
    both = np.zeros((6, 6))
    both[:3, :3] = both[3:, 3:] = r
    return both @ six @ both.T


def cross(a, b):
    """np.cross takes 20 us for three numbers."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class FloatingHand(Stage):
    """A gripper in MuJoCo that floats on its impedance, with the part between its fingers: a `Robot`.

    Friction holds the part, so it can slip and turn. The hand weighs 3.3 kg and carries itself. The sensor in its wrist feels
    hand and part, the skill gets that without their weight.

    scene: board, fixtures and parts as for `build`, or a job: a name out of JOBS, a .json file, a dict with `scene`
    part: name of the one in the hand, if there is more than one
    clearance: per side, in m
    period: s between two commands, the impedance runs at 1 kHz in between
    noise: factor on the noise of the sensor, 0.05 N and 2 mNm in every sample
    offset: x y z in the tool by which the part sits somewhere else than `tip` says
    above: x y z of the part's end over the mate at the start
    """

    wrist = (-2.8, 2.8)

    def __init__(
        self,
        scene,
        part=None,
        *,
        clearance=None,
        period=2e-3,
        seed=1,
        noise=1.0,
        offset=(0.0, 0.0, 0.0),
        above=(0.04, -0.03, 0.06),
    ):
        super().__init__(scene_of(scene, clearance), WORLD.read_text())
        m, d = self.m, self.d
        goal, part = self._goal(part)
        self.period, self.noise, self._rng = period, noise, np.random.default_rng(seed)
        self._flange, self._part = m.body("flange").id, m.body(part["body"]).id
        self._fingers = slice(m.joint("finger_joint1").qposadr[0], m.joint("finger_joint2").qposadr[0] + 1)

        grasp = part["grasp"][0]
        held = np.linalg.inv(matrix(grasp["pose"]))
        tip = held.copy()
        held[:3, 3] += offset
        # closing fingers bring the part to their middle, so along y it is our idea of it that is off
        held[1, 3], tip[1, 3] = 0, -offset[1]
        self.tip = np.array(_core.pose(tip))
        mujoco.mj_kinematics(m, d)
        end = self.mate(goal)
        end[:3, 3] += end[:3, :3] @ above
        self._close(end @ np.linalg.inv(tip), held, 0.5 * grasp["opening"])

        t = self.tool()
        hand = [m.body(n).id for n in ("hand", "left_finger", "right_finger")]
        mass = m.body_mass[hand].sum()
        com = m.body_mass[hand] @ d.xipos[hand] / mass
        self._load = part["mass"], (tip @ [*part["com"], 1])[:3]
        self._law = _core.Impedance(DT)
        turning = t[:3, :3].T @ inertia(m, d, hand, com)[3:, 3:] @ t[:3, :3]
        self._sensor = _core.Wrist(mass, t[:3, :3].T @ (com - t[:3, 3]), [0, 0, -m.site_pos[self._tcp][2], 1, 0, 0, 0], inertia=turning)
        self._heavy = about(t[:3, :3].T, inertia(m, d, [self._flange, *hand], t[:3, 3]))
        self._turned = 0.0
        self._sense(-d.sensordata[:6])
        for _ in range(100):
            self.write(hold(self._state))
        self._turned = d.time = 0.0

    def read(self) -> State:
        return self._state

    def write(self, command: Command) -> None:
        m, d = self.m, self.d
        d.ctrl[0] = command.grip
        m.actuator_forcerange[0] = -command.grip_force, command.grip_force
        self._sensor.carry(*self._load if command.holding else (0,))
        wrenches = []
        for _ in range(round(self.period / DT)):
            t = self.tool()
            w = self._law.wrench(self._state, command, about(t[:3, :3], self._heavy))
            d.xfrc_applied[self._flange] = 0
            self._push(t[:3, 3], w[:3], w[3:])
            self._push(d.subtree_com[self._flange], [0, 0, 9.81 * m.body_subtreemass[self._flange]])
            if command.holding:
                self._push(t[:3, 3] + t[:3, :3] @ self._load[1], [0, 0, 9.81 * self._load[0]])
            load = np.zeros(6)
            for _ in range(STEPS):
                self.step(1)
                # MuJoCo reports what the flange does to the hand
                load -= d.sensordata[:6] / STEPS
            wrenches.append(self._sense(load))
        # a new command shakes the hand, and its last sample is not the mean
        self._state.wrench = np.mean(wrenches, 0)

    def _push(self, at, force, torque=(0.0, 0.0, 0.0)):
        x = self.d.xfrc_applied[self._flange]
        x[:3] += force
        x[3:] += torque + cross(at - self.d.xipos[self._flange], force)

    def _sense(self, load):
        d, t, v = self.d, self.tool(), self.twist()
        self._turned += DT * float(v[3:] @ t[:3, 2])
        w = self._sensor.wrench(load + self.noise * NOISE * self._rng.normal(size=6), t, v)
        self._state = State(t, w, float(d.qpos[self._fingers].sum()), v, [self._turned])
        return w

    def _close(self, tool, held, half):
        """The hand in its place and the fingers on the part, without gravity until they hold it."""
        m, d = self.m, self.d
        tcp = np.eye(4)
        tcp[:3, 3] = m.site_pos[self._tcp]
        for body, t in ((self._flange, tool @ np.linalg.inv(tcp)), (self._part, tool @ held)):
            i = m.jnt_qposadr[m.body_jntadr[body]]
            d.qpos[i : i + 7] = _core.pose(t)
        d.qpos[self._fingers] = half + 1e-3
        still, gravity = d.qpos[:7].copy(), m.opt.gravity.copy()
        m.opt.gravity[:] = 0
        for _ in range(300):
            mujoco.mj_step(m, d)
            d.qpos[:7], d.qvel[:6] = still, 0
        m.opt.gravity[:] = gravity
        mujoco.mj_forward(m, d)
