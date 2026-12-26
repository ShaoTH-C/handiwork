import mujoco
import numpy as np
import pytest

import handiwork as hw
from handiwork.robot import Command
from handiwork.stage import matrix
from handiwork.ur5e import WORLD, UR5e

STIFF = np.array([1500.0, 1500, 1500, 100, 100, 100])


def to(robot, frame, goal, rate=(0, 0, 0, 0, 0, 0), press=None):
    """Bring the end of the part to `goal`, a pose in `frame`."""
    tip, rate = matrix(robot.tip), np.asarray(rate, float)
    tool, r = frame @ goal @ np.linalg.inv(tip), frame[:3, :3]
    turn = r @ rate[3:]
    twist = np.concatenate([r @ rate[:3] + np.cross(turn, tool[:3, 3] - (frame @ goal)[:3, 3]), turn])
    return Command(tool, twist, frame, tip, goal, STIFF, press, 0.01, 0.0, 60.0, True)


def leaned(x, y):
    a = np.hypot(x, y)
    k = np.array([[0, 0, x], [0, 0, y], [-x, -y, 0]]) / max(a, 1e-9)
    t = np.eye(4)
    t[:3, :3] += np.sin(a) * k + (1 - np.cos(a)) * k @ k
    return t


def held(robot):
    b = robot.d.xpos[robot._part], robot.d.xquat[robot._part]
    return np.linalg.inv(robot.tool()) @ matrix(np.concatenate(b))


def test_files():
    text = WORLD.read_text(encoding="utf-8")
    assert "<mesh" not in text and len(text) < 20000
    assert {"LICENSE.ur5e", "LICENSE.2f85"} <= {p.name for p in WORLD.parent.iterdir()}


@pytest.mark.parametrize("poses", [False, True])
def test_starts_with_the_part_in_the_hand(poses):
    off = np.array([3e-3, 0.2e-3, -1e-3])
    robot = UR5e("insert", poses=poses, offset=off)
    assert robot.m.body_mass[robot.m.body_rootid == robot.m.body("base").id].sum() == pytest.approx(20.9949 + 1.0526083, abs=1e-6)
    assert held(robot)[:3, 3] - matrix(robot.tip)[:3, 3] == pytest.approx(off, abs=0.2e-3)
    felt = []
    for _ in range(150):
        robot.write(to(robot, robot.tool() @ matrix(robot.tip), np.eye(4)))
        felt.append(robot.read().wrench)
    state = robot.read()
    # the offset of the sensor is up to 5 N and 0.2 Nm
    assert np.abs(np.mean(felt, 0)[:3]).max() < 0.05 and np.abs(np.mean(felt, 0)[3:]).max() < 5e-3
    assert state.opening == pytest.approx(0.016, abs=1e-3)
    assert robot.d.time == pytest.approx(150 * robot.period)
    assert robot.judge() == [0]


@pytest.mark.parametrize("poses", [False, True])
def test_presses_and_rolls_a_lean(poses):
    robot = UR5e("insert", poses=poses, above=(0.022, 0, 0.004))
    face = robot.mate()
    face[:3, 3] += 0.022 * face[:3, 0]
    rows = []

    def low(t):
        a, w = np.radians(3) * np.clip((t - 0.7) / 0.3, 0, 1), 2 * np.pi * t / 0.8
        return a * np.array([np.cos(w), np.sin(w)])

    for n in range(1100):
        t = n * robot.period
        x, y = (low(t + 1e-3) - low(t - 1e-3)) / 2e-3
        robot.write(to(robot, face, leaned(*low(t)), [0, 0, 0, -y, x, 0], press=5.0))
        if t > 1.2:
            s = robot.read()
            tip = np.linalg.inv(face) @ s.pose @ matrix(robot.tip)
            r = tip[:3, :3] @ matrix(robot.tip)[:3, :3].T
            f = r @ s.wrench[:3]
            m = r @ s.wrench[3:] + np.cross(r @ -matrix(robot.tip)[:3, 3], f)
            rows.append([f[2], tip[0, 3] - m[1] / 5, tip[1, 3] + m[0] / 5, *tip[:2, 2], *low(t)])
    x = np.array(rows)
    assert x[:, 0].mean() == pytest.approx(5, abs=0.3)
    assert np.degrees(np.abs(x[:, 3:5] - x[:, 5:7])).max() < 0.5
    # the rim carries the peg on the low side, 8 mm out
    out = np.sum(x[:, 1:3] * x[:, 3:5], 1) / np.hypot(*x[:, 3:5].T)
    assert out.mean() == pytest.approx(8e-3, abs=1e-3)


def test_observer_feels_the_contact_without_the_wrist():
    robot = UR5e("insert", above=(0.022, 0, 0.003))
    face = robot.mate()
    face[:3, 3] += 0.022 * face[:3, 0]
    observer, full, rows = hw.Observer(6, period=robot.period), np.zeros((robot.m.nv, robot.m.nv)), []
    for n in range(500):
        mujoco.mj_fullM(robot.m, robot.d, full)
        jacobian, bias, qd = robot._jacobian(robot.d), robot.d.qfrc_bias[:6].copy(), robot.d.qvel[:6].copy()
        robot.write(to(robot, face, np.eye(4), press=5.0))
        observer.step(full[:6, :6], bias, qd, robot.d.ctrl[:6])
        if n > 300:
            wrist = robot.tool()[:3, :3] @ np.reshape(robot.read().wrench, (2, 3)).T
            rows.append(observer.wrench(jacobian) - wrist.T.ravel())
    # nobody told it about the weight of the peg
    weight = robot.m.body_mass[robot._part] * 9.81
    assert np.mean(rows, 0)[:3] == pytest.approx([0, 0, -weight], abs=0.05)
    assert np.mean(rows, 0)[3:] == pytest.approx([0, 0, 0], abs=5e-3)


@pytest.mark.parametrize(("pull", "holds"), [(40.0, True), (110.0, False)])
def test_friction_holds_the_part(pull, holds):
    # two pads with 60 N each and a coefficient of 0.6 to 0.7
    robot = UR5e("insert")
    before = held(robot)[:3, 3]
    robot.d.xfrc_applied[robot._part, 2] = -pull
    for _ in range(100):
        robot.write(to(robot, robot.tool() @ matrix(robot.tip), np.eye(4)))
    slid = np.linalg.norm(held(robot)[:3, 3] - before)
    assert slid < 0.3e-3 if holds else slid > 5e-3


@pytest.mark.parametrize("robot", ["ur5e", "ur5e-pose"])
def test_puts_a_peg_in(robot):
    run = hw.run("insert", 2, robot=robot, log=False)
    assert run.ok and run.claimed, run
    assert run.peak_force < 40
