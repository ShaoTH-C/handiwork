"""A UR5e with a Robotiq 2F-85 in MuJoCo, for torques or for joint positions."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from . import _core
from .hand import inertia
from .robot import Command, State
from .scene import scene_of
from .skills import hold
from .stage import NOISE, Stage, matrix

WORLD = Path(__file__).parent / "assets" / "ur5e" / "ur5e.xml"
HOME = [2.881, -1.392, 1.977, -2.155, -1.571, -0.261]
# width of a block between the pads in m against the angle of the fingers' motor in rad
WIDTH = np.array([85, 80, 70, 60, 52, 44, 36, 30, 24, 20, 16, 10, 6, 2, 0]) * 1e-3
ANGLE = np.array([0.024, 0.0758, 0.1757, 0.2708, 0.3443, 0.4161, 0.4865, 0.5387, 0.5905, 0.6249, 0.6593, 0.7100, 0.7444, 0.7722, 0.787])
LEVER = 0.115  # m of width per rad, 0.110 to 0.118 between 8 and 50 mm


class UR5e(Stage):
    """The arm with the part between its fingers: a `Robot` with six axes, 500 commands a second and a sensor at the flange.

    Friction holds the part. The sensor has noise and an offset, which is tared before the start.

    scene, part, clearance: as for `FloatingHand`
    poses: the arm gets joint positions and follows them with its servos, `Admittance` makes them; if not, it gets torques,
        `Impedance` makes those
    noise: factor on the noise of the sensor, 0.05 N and 2 mNm in every sample
    offset: x y z in the tool by which the part sits somewhere else than `tip` says
    above: x y z of the part's end over the mate at the start
    """

    period = 2e-3
    wrist = (-6.2, 6.2)

    def __init__(
        self, scene, part=None, *, clearance=None, poses=False, seed=1, noise=1.0, offset=(0.0, 0.0, 0.0), above=(0.06, -0.04, 0.07)
    ):
        super().__init__(scene_of(scene, clearance), WORLD.read_text(encoding="utf-8"))
        m, d = self.m, self.d
        goal, part = self._goal(part)
        self.poses, self.noise, self._rng = poses, noise, np.random.default_rng(seed)
        self._part, self._motor = m.body(part["body"]).id, m.joint("right_driver_joint").qposadr[0]
        self._lag = -m.actuator_biasprm[:6, 2] / m.actuator_gainprm[:6, 0]
        self._steps = round(self.period / m.opt.timestep)
        self._ghost = mujoco.MjData(m)

        grasp = part["grasp"][0]
        held = np.linalg.inv(matrix(grasp["pose"]))
        held[:3, 3] += offset
        tip = held.copy()
        tip[:3, 3] -= offset
        # closing fingers bring the part to their middle, so along y it is our idea of it that is off
        held[1, 3], tip[1, 3] = 0, -offset[1]
        self.tip = np.array(_core.pose(tip))
        mujoco.mj_kinematics(m, d)
        end = self.mate(goal)
        end[:3, 3] += end[:3, :3] @ above
        self._q = np.array(HOME)
        self._follow(_core.pose(end @ np.linalg.inv(tip)), 60)
        self._close(held, grasp["opening"])

        t = self.tool()
        hand = [i for i in range(m.body("flange").id, m.nbody) if m.body_rootid[i] == m.body("base").id]
        mass = m.body_mass[hand].sum()
        com = m.body_mass[hand] @ d.xipos[hand] / mass
        turning = t[:3, :3].T @ inertia(m, d, hand, com)[3:, 3:] @ t[:3, :3]
        back, ft = np.linalg.inv(t), np.eye(4)
        ft[:3, :3], ft[:3, 3] = d.site("ft").xmat.reshape(3, 3), d.site("ft").xpos
        self._sensor = _core.Wrist(mass, (back @ [*com, 1])[:3], back @ ft, inertia=turning, period=self.period)
        self._zero = self._rng.uniform(-1, 1, 6) * np.repeat([5.0, 0.2], 3)
        self._load = part["mass"], (tip @ [*part["com"], 1])[:3]
        if poses:
            self._law = _core.Admittance(self.period)
        else:
            self._law = _core.Impedance(self.period)
            m.actuator_gainprm[:6, 0], m.actuator_biasprm[:6, :3] = 1, 0
            m.actuator_ctrlrange[:6] = m.actuator_forcerange[:6]
        self._state = State(self.tool(), np.zeros(6), twist=np.zeros(6))
        self._sensor.tare()
        still = hold(self._state)
        for _ in range(100):
            self.write(still)
        d.time = 0

    def read(self) -> State:
        return self._state

    def write(self, command: Command) -> None:
        m, d = self.m, self.d
        self._squeeze(command.grip, command.grip_force)
        self._sensor.carry(*self._load if command.holding else (0,))
        j, bias, ramp = self._jacobian(d), d.qfrc_bias[:6].copy(), 0
        if command.holding:
            weight = [0, 0, 9.81 * self._load[0]]
            bias += j.T @ [*weight, *np.cross(self.tool()[:3, :3] @ self._load[1], weight)]
        if self.poses:
            last = self._q.copy()
            self._follow(self._law.pose(self._state, command))
            speed = np.linalg.solve(j.T @ j + 1e-6 * np.eye(6), j.T @ self._law.twist)
            d.ctrl[:6], ramp = last + self._lag * speed, (self._q - last) / self._steps
            d.qfrc_applied[:6] = bias
        else:
            full = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, d, full)
            heavy = np.linalg.inv(j @ np.linalg.solve(full[:6, :6], j.T) + 1e-6 * np.eye(6))
            d.ctrl[:6] = j.T @ self._law.wrench(self._state, command, heavy) + bias
        load = np.zeros(6)
        for _ in range(self._steps):
            d.ctrl[:6] += ramp
            self.step(1)
            # MuJoCo reports what the flange does to the hand
            load -= d.sensordata[:6] / self._steps
        self._sense(load)

    def _sense(self, load):
        d, t = self.d, self.tool()
        raw = load + self._zero + self.noise * NOISE * self._rng.normal(size=6)
        twist = self._jacobian(d) @ d.qvel[:6]
        opening = float(np.interp(d.qpos[self._motor], ANGLE, WIDTH))
        self._state = State(t, self._sensor.wrench(raw, t, twist), opening, twist, d.qpos[:6].copy())

    def _jacobian(self, d):
        a, b = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, a, b, self._tcp)
        return np.vstack([a[:, :6], b[:, :6]])

    def _follow(self, to, rounds=2):
        """Joint positions for a pose of the tool, by damped least squares from the last ones."""
        m, k, e = self.m, self._ghost, np.zeros(6)
        for _ in range(rounds):
            k.qpos[:6] = self._q
            mujoco.mj_kinematics(m, k)
            mujoco.mj_comPos(m, k)
            here, turn = np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(here, k.site_xmat[self._tcp])
            mujoco.mju_mulQuat(turn, np.asarray(to[3:]), here * [1, -1, -1, -1])
            mujoco.mju_quat2Vel(e[3:], turn, 1)
            e[:3] = to[:3] - k.site_xpos[self._tcp]
            j = self._jacobian(k)
            self._q += j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), np.clip(e, -0.2, 0.2))

    def _squeeze(self, width, force):
        """Width between the fingers in m and N per pad."""
        self.m.actuator_forcerange[6] = np.array([-1, 1]) * LEVER * min(force, 235.0)
        self.d.ctrl[6] = np.interp(width, WIDTH[::-1], ANGLE[::-1]) * 255 / 0.8

    def _close(self, held, opening):
        """The arm in its place and the fingers on the part, without gravity until they hold it."""
        m, d = self.m, self.d
        d.qpos[:6] = d.ctrl[:6] = self._q
        mujoco.mj_kinematics(m, d)
        still, gravity = np.array(_core.pose(self.tool() @ held)), m.opt.gravity.copy()
        i, v = m.jnt_qposadr[m.body_jntadr[self._part]], m.body_dofadr[self._part]
        m.opt.gravity[:] = 0
        for n in range(1600):
            self._squeeze(opening + 4e-3 if n < 800 else 0.0, 60.0)
            if n < 1100:
                d.qpos[i : i + 7], d.qvel[v : v + 6] = still, 0
            mujoco.mj_step(m, d)
        m.opt.gravity[:] = gravity
        mujoco.mj_forward(m, d)
