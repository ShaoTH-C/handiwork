"""What a robot has to offer so that the skills can run on it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike


@dataclass(slots=True)
class State:
    """What the robot senses, once per period.

    pose: the tool in the base, as x y z and a quaternion with w first, as a 4 x 4 matrix, as its 16 numbers column by column,
        or as x y z and a rotation vector. The tool is the point between the finger tips, z points out of the hand, y is the
        way the fingers close
    wrench: force in N and torque in Nm that the surroundings put on the tool, about its origin and along its axes, without
        the weight of hand and part; `Wrist` makes it out of a force/torque sensor, `Observer` out of joint torques. An offset
        of some N that stays the same does no harm, the skill takes it out above the mate. Push with a finger against the
        finger tips of the hand and `wrench[2]` goes below zero; if it goes up, change the sign of all six. A skill that
        notices ends with the reason `wrench_sign`
    opening: width between the fingers in m; without it a part that slips goes unnoticed, and the hand waits `open_time` before it
        goes up
    twist: velocity of the tool along the axes of the base, m/s and then rad/s. `Impedance` needs it, everything else makes
        it from the poses if it is not given
    q: joint positions in rad, only for `thread`; the last one turns the hand, positive about z of the tool
    """

    pose: ArrayLike
    wrench: ArrayLike
    opening: float | None = None
    twist: ArrayLike | None = None
    q: ArrayLike | None = None


@dataclass(slots=True)
class Command:
    """What the robot should do until the next one. Poses are x y z and a quaternion with w first.

    An arm that takes torques gets them from `Impedance`, one that takes poses gets them from `Admittance`; both read the
    whole command. The fields are for a controller of your own.

    pose, twist: where the tool goes and how fast, in the base. While `press` is set the height is the one the tool has now
    frame: the mate in the base, z out of its face; `goal`, `stiffness` and `press` are seen from there
    tip: the point of the tool that is controlled, the end of the part, seen from the tool
    goal: where `tip` goes
    stiffness: N/m along x y z and Nm/rad about them, critically damped
    press: force in N against z; the stiffness along z is 0 then. None: z is held like the rest
    speed: how fast to approach while there is nothing to press on, m/s; 0 counts as 0.03
    zero: what `State.wrench` was in free air above the mate, zeros before. Both laws take it off, a controller of your own
        that presses has to do so, too
    first: the first command of a skill, both laws begin again with it

    For the gripper:
    grip, grip_force: width between the fingers in m, and the largest force in N. The part is held with a width of 0
    holding: the part hangs in the hand, for the payload of the arm
    """

    pose: np.ndarray
    twist: np.ndarray
    frame: np.ndarray
    tip: np.ndarray
    goal: np.ndarray
    stiffness: np.ndarray
    press: float | None
    speed: float
    grip: float
    grip_force: float
    holding: bool
    zero: np.ndarray = field(default_factory=lambda: np.zeros(6))
    first: bool = False


class Robot(Protocol):
    """The class to write for your arm: two numbers and two methods, nothing to inherit from. `read` and `write` are called in
    turn, `read` first.

        class MyArm:
            period = 0.002
            wrist = (-2.8, 2.8)

            def read(self):
                self.state = hw.State(pose=..., wrench=..., twist=..., opening=..., q=...)
                return self.state

            def write(self, command):
                ...                             # torques from hw.Impedance, or poses from hw.Admittance

        done = hw.insert(MyArm(), hw.Peg(radius=8e-3), hw.Hole(radius=8.1e-3, depth=0.025), at=[0.5, 0.1, 0.12], tip=0.045)

    `examples/own_robot.py` is a complete one, `FloatingHand` and `UR5e` are others.

    period: s between two commands, whole milliseconds from 1 to 10
    wrist: lowest and highest angle of the last joint in rad, None if it turns without end; only `thread` asks for it
    """

    period: float
    wrist: tuple[float, float] | None

    def read(self) -> State:
        """Wait for the next period and return what the robot senses."""

    def write(self, command: Command) -> None:
        """Follow this until the next one comes. Return at once."""
