import math
import warnings

import mujoco
import numpy as np
import pytest

import handiwork as hw
from handiwork import _core
from handiwork.skills import hold
from handiwork.stage import matrix

DOWN = [0.0, 1.0, 0.0, 0.0]
HEAVY = [3.0, 3.0, 3.0, 0.03, 0.03, 0.03]


def state(x=0.0, z=0.0, wrench=(0, 0, 0, 0, 0, 0), twist=(0, 0, 0, 0, 0, 0)):
    return hw.State([0.5 + x, 0.0, 0.2 + z, *DOWN], wrench, twist=twist)


def pressing(force=5.0, speed=0.02):
    c = hold(state())
    c.frame, c.tip = np.array([0.5, 0, 0.15, 1, 0, 0, 0]), np.array([0, 0, 0.05, *DOWN])
    c.goal, c.press, c.speed = np.array([0.0, 0, 0, 1, 0, 0, 0]), force, speed
    c.stiffness = np.array([1500.0, 1500, 0, 80, 80, 80])
    return c


def test_impedance_is_a_spring():
    c = hold(state())
    law = hw.Impedance(1e-3)
    assert law.wrench(state(x=1e-3, z=-2e-3), c, HEAVY) == pytest.approx([-2, 0, 4, 0, 0, 0], abs=1e-9)
    # critically damped: 2 sqrt(k m)
    assert hw.Impedance().wrench(state(twist=(0.1, 0, 0, 0, 0, 0)), c, np.diag(HEAVY))[0] == pytest.approx(-0.2 * math.sqrt(6000))


@pytest.mark.parametrize("offset", [0.0, 3.0])
def test_impedance_presses(offset):
    law, c, z, v = hw.Impedance(2e-3), pressing(), 0.0, 0.0
    c.zero = np.array([0, 0, offset, 0, 0, 0])
    force = []
    for _ in range(1000):
        # a mass of 3 kg over a stiff ground, 3 mm down
        push = max(0.0, -2e5 * (z + 3e-3) - 500 * v) if z < -3e-3 else 0.0
        w = law.wrench(state(z=z, wrench=(0, 0, offset - push, 0, 0, 0), twist=(0, 0, v, 0, 0, 0)), c, HEAVY)
        for _ in range(20):
            push = max(0.0, -2e5 * (z + 3e-3) - 500 * v) if z < -3e-3 else 0.0
            v += (w[2] + push) / 3 * 1e-4
            z += v * 1e-4
        force.append(push)
        assert v > -0.03
    assert force[-1] == pytest.approx(5, abs=0.05) and max(force) < 15


@pytest.mark.parametrize(("light", "softer"), [(2e-2, 0), (2e-3, 1), (5e-4, 1)])
def test_a_light_wrist_does_not_shake(light, softer):
    law, dt, w = hw.Impedance(2e-3), 2e-3, np.zeros(3)
    c, tool, turn = hold(state()), matrix(state().pose), matrix(_core.pose([0, 0, 0, math.radians(20), 0, 0]))
    c.goal = np.array(_core.pose(tool @ turn))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for _ in range(500):
            r, m = tool[:3, :3], np.diag([3.0, 3, 3, 0, 0, 0])
            m[3:, 3:] = r @ np.diag([0.05, 0.05, light]) @ r.T
            torque = law.wrench(hw.State(tool, [0.0] * 6, twist=[0, 0, 0, *w]), c, m)[3:]
            w = w + dt * np.linalg.solve(m[3:, 3:], torque)
            tool[:3, :3] = matrix(_core.pose([0, 0, 0, *(dt * w)]))[:3, :3] @ r
            assert np.abs(w).max() < 10
    assert np.abs(w).max() < 1e-2 and tool == pytest.approx(matrix(c.goal), abs=1e-3)
    assert len(said) == softer and all("too light for 120 Nm/rad about" in str(s.message) for s in said)


def test_admittance_goes_where_the_command_is_and_gives_way():
    law, c, s = hw.Admittance(8e-3, mass=10, inertia=0.5), hold(state()), state()
    c.goal = c.goal + [0.01, 0, 0, 0, 0, 0, 0]
    for _ in range(250):
        s = hw.State(law.pose(s, c), [0.0] * 6)
    assert s.pose == pytest.approx([0.51, 0, 0.2, *DOWN], abs=1e-5) and np.abs(law.twist).max() < 1e-3
    for _ in range(250):
        s = hw.State(law.pose(s, c), [4.0, 0, 0, 0, 0, 0])
    assert s.pose[0] == pytest.approx(0.51 + 4 / 2000, abs=1e-5)
    c.zero = np.array([4.0, 0, 0, 0, 0, 0])
    for _ in range(250):
        s = hw.State(law.pose(s, c), [4.0, 0, 0, 0, 0, 0])
    assert s.pose[0] == pytest.approx(0.51, abs=1e-5)


def test_a_law_begins_again():
    c, push = pressing(), (0, 0, -4, 0, 0, 0)
    here, there = state(wrench=push), state(x=0.3, wrench=push)
    used, fresh = hw.Impedance(), hw.Impedance().wrench(there, c, HEAVY)
    first = used.wrench(here, c, HEAVY)
    for _ in range(150):
        last = used.wrench(here, c, HEAVY)
    assert last[2] - first[2] == pytest.approx(-0.75, abs=0.05)
    assert used.wrench(there, c, HEAVY) == pytest.approx(fresh)
    for _ in range(150):
        used.wrench(there, c, HEAVY)
    used.reset()
    assert used.wrench(there, c, HEAVY) == pytest.approx(fresh)

    law = hw.Admittance(8e-3)
    law.pose(state(), hold(state()))
    # somebody else moves it by 2 cm, the next skill begins 4 mm further on, and then it is only late
    for x, first, at in ((0.02, False, 0.02), (0.024, True, 0.024), (0.034, False, 0.024)):
        s = state(x)
        c = hold(state(at))
        c.first = first
        assert law.pose(s, c) == pytest.approx(state(at).pose, abs=1e-6)


def test_wrist_takes_out_the_weight():
    mass, com, part = 0.7, np.array([0.01, 0.0, -0.06]), np.array([0, 0, 0.03])
    sensor = np.array([0, 0, -0.1, math.cos(0.4), 0, 0, math.sin(0.4)])
    wrist = hw.Wrist(mass, com, sensor)
    s = matrix(sensor)

    def raw(tool, *loads):
        f, n = np.zeros(3), np.zeros(3)
        for m, c in loads:
            w = matrix(tool)[:3, :3].T @ [0, 0, -9.81 * m]
            f, n = f + w, n + np.cross(c - s[:3, 3], w)
        return np.concatenate([s[:3, :3].T @ f, s[:3, :3].T @ n])

    for q in (DOWN, [0.5, 0.5, 0.5, 0.5]):
        tool = [0.4, 0, 0.3, *q]
        assert hw.Wrist(mass, com, sensor).wrench(raw(tool, (mass, com)), tool) == pytest.approx([0] * 6, abs=1e-12)
    tool = [0.4, 0, 0.3, *DOWN]
    wrist.carry(0.2, part)
    pushed = raw(tool, (mass, com), (0.2, part))
    push = np.array([1.0, 2, -5, 0, 0, 0])
    pushed[:3] += s[:3, :3].T @ push[:3]
    pushed[3:] += s[:3, :3].T @ np.cross(-s[:3, 3], push[:3])
    assert wrist.wrench(pushed, tool, [0] * 6) == pytest.approx(push, abs=1e-12)
    # an offset goes away with the next 0.1 s of free air
    drift = np.array([3.0, -1, 2, 0.1, 0, 0])
    wrist.tare()
    for _ in range(100):
        assert wrist.taring
        wrist.wrench(raw(tool, (mass, com), (0.2, part)) + drift, tool)
    assert not wrist.taring
    assert wrist.wrench(pushed + drift, tool) == pytest.approx(push, abs=1e-9)


@pytest.mark.parametrize("tare", [False, True])
def test_wrist_for_a_second_job(tare):
    """The arm goes somewhere else in between, and nobody tells the wrist."""
    wrist = hw.Wrist(0.7, [0.01, 0.0, -0.06], period=2e-3)

    def hangs(tool):
        r = matrix(tool)[:3, :3].T
        f = r @ [0, 0, -9.81 * 0.7]
        return [*f, *np.cross([0.01, 0.0, -0.06], f)]

    here, there = [0.4, 0, 0.3, *DOWN], [0.6, 0.2, 0.3, 0.0, math.cos(0.8), math.sin(0.8), 0.0]
    for _ in range(100):
        wrist.wrench(hangs(here), here)
    if tare:
        wrist.tare()
    felt = [wrist.wrench(hangs(there), there) for _ in range(200)]
    assert np.abs(felt).max() < 0.01


def test_observer_feels_a_push_without_a_sensor():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.001"/><worldbody>
      <body><joint axis="0 0 1"/><geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="2"/>
        <body name="hand" pos="0.4 0 0"><joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1"/></body>
      </body></worldbody></mujoco>""")
    d, full = mujoco.MjData(m), np.zeros((2, 2))
    d.qpos[:] = 0.3, 0.4
    observer, tau, out = hw.Observer(2), np.zeros(2), None
    for k in range(400):
        mujoco.mj_forward(m, d)
        mujoco.mj_fullM(m, d, full)
        out = observer.step(full, d.qfrc_bias, d.qvel, tau)
        tau = d.qfrc_bias - 0.5 * d.qvel
        d.qfrc_applied[:] = tau + [0.5, -0.8] if k > 100 else tau
        mujoco.mj_step(m, d)
    assert out == pytest.approx([0.5, -0.8], abs=0.02)
    with pytest.raises(ValueError, match="mass: expected 2 x 2"):
        observer.step(np.eye(3), [0, 0], [0, 0], [0, 0])
    for bad in ((full * math.nan, *[[0, 0]] * 3), (full, [math.nan, 0], [0, 0], [0, 0]), (full, [0, 0], [0, 0], [math.inf, 0])):
        with pytest.raises(ValueError, match="finite numbers"):
            observer.step(*bad)
    assert np.isfinite(observer.step(full, d.qfrc_bias, d.qvel, tau)).all()


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: hw.Impedance(8), "period = 8: seconds between two calls"),
        (lambda: hw.Admittance(8e-3, mass=0), "mass = 0 and inertia = 1: kg and kg m"),
        (lambda: hw.Wrist(700, [0, 0, 0]), "mass = 700 kg"),
        (lambda: hw.Wrist(0.7, [0, 0, 60]), "com = .*60.* m, seen from the tool"),
        (lambda: hw.Impedance().wrench(state(), hold(state()), 3.0), "inertia: 6 x 6, or the six numbers"),
        (lambda: hw.Impedance(0.0125), "period = 0.0125: seconds between two calls, from 0.0005 to 0.01"),
        (lambda: hw.Impedance().wrench(hw.State([0.5, 0, 0.2, *DOWN], [0.0] * 6), hold(state()), HEAVY), "Impedance needs State.twist"),
        (lambda: hw.Observer(0), "joints = 0"),
        (lambda: hw.Observer(7, gain=600), "gain = 600: 1/s, more than 0 and at most half of 1 / period, here 500"),
    ],
)
def test_wrong_numbers_are_refused(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()


def test_arm_takes_a_command():
    arm, q = hw.Arm(), [0.0, -0.311015, 0.0, -2.347423, 0.0, 2.036408, 0.785398]
    sense, here = [0.0, *q, *[0] * 7, 0.08, *[0] * 6], arm.fk(q)
    c = hold(hw.State(here, [0] * 6))
    tau, now = arm.update(sense, c)
    assert now["tip_in_c"] == pytest.approx(here)
    c.goal = c.goal + [0.001, 0, 0, 0, 0, 0, 0]
    more = np.subtract(hw.Arm().update(sense, c)[0], tau)
    assert np.linalg.pinv(np.transpose(arm.jacobian(q))) @ more == pytest.approx([2, 0, 0, 0, 0, 0], abs=1e-3)
