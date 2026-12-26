from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import handiwork as hw
from handiwork.check import check
from handiwork.trial import Late

EXAMPLE = Path(__file__).parents[2] / "examples" / "own_robot.py"


def example():
    if not EXAMPLE.exists():
        pytest.skip("no repository around")
    space = {}
    exec(EXAMPLE.read_text(encoding="utf-8").split("\ndone = ")[0], space)  # noqa: S102
    return space["robot"]


def late(robot, periods):
    return Late(robot, periods)


@pytest.mark.parametrize(
    "robot",
    [lambda: hw.FloatingHand("insert"), lambda: hw.UR5e("insert"), lambda: hw.UR5e("insert", poses=True), example],
    ids=["hand", "ur5e", "ur5e-pose", "own_robot"],
)
def test_ready(robot):
    robot = robot()
    found = check(robot, tip=getattr(robot, "tip", 0.045))
    assert found.ok and str(found).count(" ok") == 6, f"\n{found}"
    assert abs(found.weight[0]) < 0.2 and abs(found.late) < 0.01 and max(found.twist) < 0.05, f"\n{found}"


class BaseAxes(hw.FloatingHand):
    """Its sensor has the axes of the base, like the force of a UR."""

    def _sense(self, load):
        return super()._sense((load.reshape(2, 3) @ self.tool()[:3, :3].T).ravel())


def test_wrench_in_the_axes_of_the_base():
    robot = BaseAxes("insert")
    found = check(robot, tip=robot.tip)
    assert not found.ok and "axes" in found.look["weight"] and "roll" in found.look, f"\n{found}"


def test_part_that_is_heavier_than_told():
    robot = hw.FloatingHand("insert")
    robot.d.xfrc_applied[robot._part, 2] = -0.2 * 9.81
    found = check(robot, tip=robot.tip)
    assert found.look["weight"].startswith("0.20 kg more"), f"\n{found}"
    assert found.weight[0] == pytest.approx(0.2 * 9.81, abs=0.05) and found.off[0] == pytest.approx(1e-3, abs=1e-4)


def test_hand_that_is_late():
    robot = hw.FloatingHand("insert")
    found = check(late(robot, 50), tip=robot.tip)
    assert list(found.look) == ["late"] and found.late == pytest.approx(0.1, abs=5e-3), f"\n{found}"


def test_hand_that_does_not_move():
    robot = hw.FloatingHand("insert")
    found = check(late(robot, 10**6), tip=robot.tip)
    assert not found.ok and "6 deg from where it should be" in found.stopped, f"\n{found}"
    assert found.look["late"] == "not measured" and "noise" not in found.look


class Blind:
    """Is where it was sent one period later, and its sensor is off."""

    period, pose = 4e-3, [0.5, 0.1, 0.3, 0, 1, 0, 0]

    def read(self):
        return hw.State(self.pose, np.zeros(6))

    def write(self, command):
        self.pose = command.pose


def test_sensor_that_is_off():
    found = check(Blind(), tip=0.045)
    assert found.look == {"noise": "it never changes: is the sensor on?"}
    assert found.late == pytest.approx(4e-3, abs=1e-5) and max(found.off) < 1e-9
    assert found.twist is None and str(found).count("not given") == 3


def test_what_is_no_wrench():
    robot = SimpleNamespace(period=2e-3, read=lambda: hw.State(Blind.pose, np.zeros(3)), write=lambda command: None)
    with pytest.raises(ValueError, match="State.wrench: expected 6 finite numbers"):
        check(robot, tip=0.045)
