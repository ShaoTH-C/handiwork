"""The arm controller in closed loop with MuJoCo: a peg held by friction, no skills."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from handiwork import _core

PANDA = Path(__file__).parents[2] / "assets" / "panda"
ARM = (PANDA / "arm.json").read_text()
HOME = json.loads(ARM)["home"]
DOWN = [0.0, 1.0, 0.0, 0.0]
R = 0.008
PEG = """<body name="peg" pos="{} {} {}"><freejoint/><geom type="cylinder" size="0.008 0.03" pos="0 0 0.03" mass="{}"
  contype="12" conaffinity="15" condim="4" friction="0.3 0.005 0.0001" solref="0.001 1" solimp="0.99 0.999 0.0001"/></body>"""
SOFT = (400, 400, 400, 75, 75, 75)


class Cell:
    """Tool pointing down at `at`, a 16 mm peg in the grip, its tip 40 mm below the tool centre."""

    def __init__(self, at=(0.5, 0.0, 0.12), mass=0.1, payload=True, noise=0.0):
        self.arm = _core.Arm(ARM)
        q = self.arm.ik([*at, *DOWN], HOME, HOME)
        xml = (PANDA / "panda.xml").read_text().replace("<!--HW:WORLD-->", PEG.format(at[0], at[1], at[2] - 0.04, mass))
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = d = mujoco.MjData(self.m)
        self.push = None
        self.rng, self.noise = np.random.default_rng(0), noise
        d.qpos[:9] = [*q, R, R]
        peg = d.qpos[9:].copy()
        mujoco.mj_forward(self.m, d)
        for i in range(400):
            if i < 200:
                d.qpos[9:], d.qvel[9:] = peg, 0
            d.ctrl[:7] = d.qfrc_bias[:7] + 1000 * (np.array(q) - d.qpos[:7]) - 40 * d.qvel[:7]
            mujoco.mj_step(self.m, d)
        if payload:
            self.arm.set_payload(mass, [0, 0, 0.01], [3.16e-5, 3.16e-5, 3.2e-6, 0, 0, 0])

    def tick(self, setpoint):
        d = self.d
        for _ in range(2):
            d.xfrc_applied[:] = 0
            if self.push:
                name, force = self.push
                body = self.m.body(name).id
                d.xfrc_applied[body, :3] = force
                d.xfrc_applied[body, 3:] = np.cross(d.xpos[body] - d.xipos[body], force)
            mujoco.mj_step(self.m, d)
        ft = d.sensordata[:6] + self.noise * self.rng.normal(size=6) * [0.05, 0.05, 0.05, 0.002, 0.002, 0.002]
        sense = [d.time, *d.qpos[:7], *d.qvel[:7], d.qpos[7] + d.qpos[8], *ft]
        d.ctrl[:7], state = self.arm.update(sense, json.dumps(setpoint))
        return state

    def run(self, ticks, setpoint):
        return [self.tick(setpoint) for _ in range(ticks)]


def task(origin, lift=0.0, k=SOFT, press=None, touch=0.0, lean=(0.0, 0.0), rate=0.0):
    """C at `origin` with the axes of W; `lean` is the tilt towards x and y in rad, turning about z at `rate`."""
    x, y = lean
    a = np.hypot(x, y)
    s = 0.5 * np.sinc(a / 2 / np.pi)
    return {"task": {
        "frame": [*origin, 1, 0, 0, 0], "tip": [0, 0, 0.04, *DOWN], "pose_ref": [0, 0, lift, np.cos(a / 2), -s * y, s * x, 0],
        "twist_ref": [0, 0, -touch, -rate * x, -rate * y, 0], "force_axis": [False, False, press is not None, False, False, False],
        "stiffness": list(k), "zeta": [1.0] * 6, "wrench_ref": [0, 0, press or 0.0, 0, 0, 0], "posture": HOME,
    }}  # fmt: skip


def column(states, key):
    return np.array([s[key] for s in states])


def rolling(cell, origin, press, seconds=2.4, period=0.8, angle=0.05236):
    states = []
    for i in range(int(seconds * 1000)):
        a, w = angle * min(1, i / 200), 2 * np.pi / period
        phi = w * i * 1e-3
        states.append(cell.tick(task(origin, press=press, lean=(a * np.cos(phi), a * np.sin(phi)), rate=w)))
    return states


def test_joint_sine():
    c = Cell()
    mid, w, t0 = c.d.qpos[:7].copy(), np.pi, c.d.time
    c.d.qpos[:7] += 0.3
    c.d.qpos[7:9] = 0.04

    def wave(t):
        return 0.3 * np.array([np.cos(w * t), -w * np.sin(w * t), -w * w * np.cos(w * t)])

    error = 0
    for _ in range(2000):
        q, qd, qdd = wave(c.d.time + 1e-3 - t0)
        c.tick({"joint": {"q": list(mid + q), "qd": [qd] * 7, "qdd": [qdd] * 7}})
        error = max(error, abs(c.d.qpos[:7] - mid - wave(c.d.time - t0)[0]).max())
    assert error < 2e-3


@pytest.mark.parametrize(("force", "touch"), [(5, 0.005), (5, 0.01), (10, 0.01), (20, 0.01)])
def test_press_on_the_table(force, touch):
    c = Cell(at=(0.5, 0, 0.0425))
    c.run(150, task((0.5, 0, 0), lift=0.0025))
    fz = column(c.run(900, task((0.5, 0, 0), press=force, touch=touch)), "w_ext_c")[:, 2]
    assert fz[-200:] == pytest.approx(force, rel=0.05)
    # the tip weighs up to 11 kg, stopping it shows as 1.26 N per mm/s behind the 40 Hz filter
    assert fz.max() < max(1.3 * force, force + 1260 * touch)


def test_stiffness():
    c = Cell()
    origin = (0.5, 0, 0.08)
    before = c.run(400, task(origin))[-1]
    c.push = ("peg", [10, 0, 0])
    after = c.run(2000, task(origin))[-1]
    moved = np.subtract(after["tip_in_c"][:3], before["tip_in_c"][:3])
    assert moved == pytest.approx([10 / 400, 0, 0], abs=0.1 * 10 / 400)
    assert after["w_ext_c"][:3] == pytest.approx([10, 0, 0], abs=0.05)


@pytest.mark.parametrize("push", [[0, 20, 0], [20, 0, 0], [0, 14, -14]])
def test_tool_stays_while_the_elbow_is_pushed(push):
    c = Cell()
    hold = task((0.5, 0, 0.08), k=(1000, 1000, 1000, 75, 75, 75))
    before = c.run(300, hold)[-1]
    c.push = ("link4", push)
    pushed = c.run(1000, hold)
    c.push = None
    tip = column(pushed + c.run(500, hold), "tip_in_c")[:, :3] - before["tip_in_c"][:3]
    assert np.linalg.norm(tip, axis=1).max() < 1e-3
    assert np.abs(column(pushed, "w_ext_c")).max() < 0.05


def test_residual_follows_a_joint_torque():
    c = Cell()
    hold = task((0.5, 0, 0.08), k=(1000, 1000, 1000, 75, 75, 75))
    c.run(200, hold)
    c.d.qfrc_applied[3] = 5.0
    states = c.run(200, hold)
    assert states[100]["residual"][3] == pytest.approx(5 * 0.95, abs=0.1)
    assert not states[10]["pushed"] and states[199]["pushed"]


def test_weight_of_an_unknown_part():
    c = Cell(mass=0.5, payload=False)
    w = c.run(600, "hold")[-1]["w_ext_c"]
    assert w[:3] == pytest.approx([0, 0, -0.5 * 9.81], abs=0.02 * 4.905)


def test_rolling_in_free_air_feels_nothing():
    c = Cell()
    c.arm.bias_wrench()
    c.run(150, task((0.5, 0, 0.08)))
    w = column(rolling(c, (0.5, 0, 0.08), None, seconds=1.6), "w_ext_c")
    assert np.linalg.norm(w[:, :3], axis=1).max() < 0.3
    assert np.linalg.norm(w[:, 3:], axis=1).max() < 0.01


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_centre_of_pressure_runs_around_the_rim(noise):
    c = Cell(at=(0.5, 0, 0.0425), noise=noise)
    c.arm.bias_wrench()
    c.run(150, task((0.5, 0, 0), lift=0.0025))
    c.run(800, task((0.5, 0, 0), press=5, touch=0.005))
    states = rolling(c, (0.5, 0, 0), 5)[600:]
    w, q = column(states, "w_ext_c"), column(states, "tip_in_c_f")[:, 3:]
    # part axis in the plane of C points to the lowest point of the tip
    u = np.stack([q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2], q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1]], axis=1)
    u /= np.linalg.norm(u, axis=1)[:, None]
    cop = np.stack([-w[:, 4], w[:, 3]], axis=1) / w[:, 2:3]
    assert np.abs(w[:, 2] - 5).max() < 1.5
    assert np.sqrt(((cop - R * u) ** 2).sum(axis=1).mean()) < 1e-3
