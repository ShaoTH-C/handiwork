from dataclasses import replace

import numpy as np
import pytest

import handiwork as hw
from handiwork.stage import matrix

CALL = {"insert": hw.insert, "mesh": hw.mesh, "thread": hw.thread}


def go(job, robot, **options):
    """The skill, with an estimate that is wrong by a few mm."""
    part, mate = hw.mates(robot)
    at = robot.mate()
    at[:3, 3] += [3e-3, -2e-3, 3e-4]
    return CALL[job](robot, part, mate, at, tip=robot.tip, **options)


@pytest.mark.parametrize("job", CALL)
def test_skill(job):
    robot = hw.FloatingHand(job, seed=4)
    done = go(job, robot, log=job == "insert")
    assert done.ok and done.reason == "" and robot.judge() == [1], done
    assert done.at[:3] == pytest.approx(robot.mate()[:3, 3], abs=1.2e-3)
    assert done.events[-1]["detail"] == "success" and done.peak_force < 40
    if job == "insert":
        log = done.log
        assert np.diff(log.t) == pytest.approx(robot.period) and len(log.t) == pytest.approx(done.time / robot.period, abs=1)
        assert done.depth == pytest.approx(0.025, abs=2e-4) and log.tip[:, 2].min() == pytest.approx(-0.025, abs=3e-4)
        assert np.nanmax(log.sigma) > 3 * log.sigma[-1] and done.sigma < 1e-3
    let_go = robot.mate()[2, 3] - done.depth + robot.tip[2]
    assert robot.tool()[2, 3] - let_go == pytest.approx(0.07, abs=5e-3)


def test_stepper_by_hand():
    robot = hw.FloatingHand("insert", clearance=1e-4, period=4e-3)
    part, mate = hw.mates(robot)
    at = robot.mate()
    at[0, 3] += 4e-3
    task = hw.Insert(part, mate, at, tip=robot.tip, period=robot.period, wrist=robot.wrist)
    seen, shown = {}, None
    state = robot.read()
    while not task.done:
        seen.setdefault(task.phase, task.estimate[1])
        robot.write(task.tick(state))
        state = robot.read()
        shown = shown or task.grid()
    assert task.result.ok, task.result
    assert list(seen) == ["hover", "bias", "touch", "feel", "level", "push", "check", "release"]
    assert seen["feel"] > 2e-3 > seen["push"]
    x, y, p = shown
    assert p.shape == (len(y), len(x)) and p.sum() == pytest.approx(1, abs=1e-4)


class Backwards(hw.FloatingHand):
    """The skill hears what the tool does to the world."""

    def read(self):
        s = super().read()
        return replace(s, wrench=-s.wrench)


class AllBackwards(hw.FloatingHand):
    """So does the impedance under it, and it hardly presses."""

    def _sense(self, load):
        self._state.wrench = w = -super()._sense(load)
        return w


class Unplugged(hw.FloatingHand):
    def read(self):
        return replace(super().read(), wrench=np.zeros(6))


@pytest.mark.parametrize(("robot", "reason"), [(Backwards, "wrench_sign"), (AllBackwards, "wrench_sign"), (Unplugged, "no_force")])
def test_wrench_that_is_wrong(robot, reason):
    robot = robot("insert")
    done = go("insert", robot)
    assert done.reason == reason, done.events
    assert robot.judge() == [0] and done.time < 5 and done.peak_force < 10


def test_pose_and_wrench_alone_and_a_sensor_that_nobody_zeroed():
    class Little(hw.FloatingHand):
        def _sense(self, load):
            return super()._sense(load + np.array([0, 0, 3.0, 0, 0, 0]))

        def read(self):
            s = super().read()
            return hw.State(s.pose, s.wrench)

    done = go("insert", Little("insert", clearance=1e-4), log=True)
    begin = {e["detail"]: e["t"] for e in done.events}
    feels = (done.log.t > begin["feel"] + 0.1) & (done.log.t < begin["level"])
    assert done.ok and np.median(done.log.wrench[feels, 2]) == pytest.approx(5, abs=0.3), done


@pytest.mark.parametrize("bevel", [3e-4, 5e-4, 1e-3])
def test_bevel_that_nobody_named(bevel):
    """The peg stands on the bevel first and slides in from there."""
    hole = {"name": "hole", "kind": "hole", "at": [0, 0], "radius": 8e-3, "clearance": 1e-4, "depth": 0.025, "chamfer": bevel}
    peg = {"name": "peg", "kind": "peg", "radius": 8e-3, "length": 0.06, "pose": [0, 0.2, 0, 1, 0, 0, 0]}
    for x in (0.4 * bevel, 0.8 * bevel):
        robot = hw.FloatingHand({"fixtures": [hole], "parts": [peg]})
        at = robot.mate()
        at[0, 3] += x
        done = hw.insert(robot, hw.Peg(8e-3), hw.Hole(8.1e-3, 0.025), at, tip=robot.tip, error=1e-3)
        assert done.ok and robot.judge() == [1], (x, done)


@pytest.mark.parametrize("off", [-2.5e-3, -1.4e-3, 1.4e-3, 2.5e-3])
def test_straight_in_with_a_wrong_height(off):
    robot = hw.FloatingHand("insert", clearance=5e-4)
    at = robot.mate()
    at[2, 3] += off
    done = hw.insert(robot, *hw.mates(robot), at, tip=robot.tip, error=5e-4, axial_error=3e-3, grip_sigma=(3e-4, 3e-4))
    assert done.ok and robot.judge() == [1], done
    assert done.depth == pytest.approx(0.025 + off, abs=1.5 * done.depth_error)


class Blind(hw.FloatingHand):
    """Does not say how far its fingers are open, and moves them half a second late."""

    def __init__(self, *args, **options):
        self.late = None
        super().__init__(*args, **options)
        self.late = []

    def read(self):
        return replace(super().read(), opening=None)

    def write(self, command):
        if self.late is not None:
            self.late.append((command.grip, command.grip_force))
            grip, force = self.late[max(0, len(self.late) - round(0.5 / self.period))]
            command = replace(command, grip=grip, grip_force=force)
        super().write(command)


@pytest.mark.parametrize("job", CALL)
def test_slow_fingers_without_a_width(job):
    robot = Blind(job, seed=4)
    done = go(job, robot)
    assert done.ok and robot.judge() == [1], done


def test_time_is_up():
    done = go("insert", hw.FloatingHand("insert"), limit=1.5)
    assert (done.ok, done.reason) == (False, "timeout") and done.time == pytest.approx(1.5, abs=3e-3)


def test_too_much_force():
    class Hit(hw.FloatingHand):
        n = 0

        def read(self):
            self.n += 1
            s = super().read()
            return s if self.n < 1200 else replace(s, wrench=s.wrench + [0, 80.0, 0, 0, 0, 0])

    robot = Hit("insert")
    done = go("insert", robot, max_force=50)
    assert done.reason == "overload" and "N on the part" in done.events[-1]["why"], done.events
    here, still = robot.tool()[:3, 3], hw.hold(robot.read())
    for _ in range(100):
        robot.write(still)
    assert np.linalg.norm(robot.twist()[:3]) < 5e-3 and robot.tool()[:3, 3] == pytest.approx(here, abs=2e-3)


def test_part_that_is_gone():
    class Loose(hw.FloatingHand):
        def write(self, command):
            super().write(replace(command, grip=0.05) if self.d.time > 1.0 else command)

    done = go("insert", Loose("insert"))
    assert done.reason == "slipped" and "fingers at" in done.events[-1]["why"], done.events


def test_offset_of_the_part():
    robot = hw.FloatingHand("insert", clearance=1e-4, offset=(3e-3, 4e-4, -1e-3))
    held = np.linalg.inv(robot.tool()) @ matrix(np.concatenate([(b := robot.d.body("part_peg16")).xpos, b.xquat]))
    assert (held - matrix(robot.tip))[:3, 3] == pytest.approx([3e-3, 4e-4, -1e-3], abs=1e-4)
    done = go("insert", robot, axial_error=2e-3)
    assert done.ok and done.rolls <= 2 and done.offset == pytest.approx([3e-3, 0], abs=6e-4), done
    assert done.at[:3] == pytest.approx(robot.mate()[:3, 3] - [0, 0, 1e-3], abs=5e-4)


def test_centre_of_pressure_while_the_lean_rolls():
    """The hand is heavy and shakes, and all of that has to be out of the wrench."""
    robot = hw.FloatingHand("insert", above=(0.022, 0, 0.004), noise=0.0)
    face, tip = robot.mate(), matrix(robot.tip)
    face[:3, 3] += 0.022 * face[:3, 0]
    felt = []
    for n in range(900):
        t = n * robot.period
        a, w = np.radians(3) * np.clip((t - 0.6) / 0.3, 0, 1), 2 * np.pi * 1.25
        x, y = low = a * np.array([np.cos(w * t), np.sin(w * t)])
        goal = np.eye(4)
        goal[:3, :3] = matrix([0, 0, 0, np.cos(a / 2), *(np.sin(a / 2) / max(a, 1e-9) * np.array([-y, x, 0]))])[:3, :3]
        tool, turn = face @ goal @ np.linalg.inv(tip), w * np.array([-x, -y, 0])
        twist = np.concatenate([np.cross(turn, tool[:3, 3] - face[:3, 3]), turn])
        stiff = np.array([1500.0, 1500, 1500, 100, 100, 100])
        robot.write(hw.Command(tool, twist, face, tip, goal, stiff, 5.0, 0.01, 0.0, 60.0, True))
        if t > 1:
            s = robot.read()
            f = s.pose[:3, :3] @ s.wrench[:3]
            m = s.pose[:3, :3] @ s.wrench[3:] + np.cross((s.pose - s.pose @ tip)[:3, 3], f)
            felt.append([f[2], (x * -m[1] + y * m[0]) / f[2] / a])
    force, out = np.array(felt).T
    assert np.median(force) == pytest.approx(5, abs=0.1) and np.median(out) == pytest.approx(8e-3, abs=3e-4), low
