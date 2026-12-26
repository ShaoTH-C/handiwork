"""Whether a robot is ready for the skills, seen in free air."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from .robot import Command, Robot, State
from .skills import _drive, _end, _options, _stop, hold
from .stage import matrix

# N and Nm, s, m and rad
NOISE = 0.8, 0.09  # with it 44 of 44 pegs went in at 0.1 mm, with four times as much 22
ROLL = 0.1, 0.005  # comes back in every round: 5 mNm move the point of contact by 1 mm while they press with 5 N
WEIGHT = 1.0, 0.05  # at 3 degrees half of ROLL is left of it
LATE = (0.03,)  # a peg lands with 13, 21, 36, 49 N on a hand that is 6, 16, 30, 50 ms late
OFF = 5e-3, math.radians(1.5)  # half of what ends as `no_path`, half of the lean
TWIST = 0.3, 0.3  # along the axes of the tool it is 1.4
LOST = 0.01, 0.1
HIT = 30.0

LEAN, ROUND = 3, 0.8
FEEL = np.array([1500.0, 1500, 1500, 100, 100, 80])
# s, then degrees about x, about y, and of the lean that rolls
WAY = np.array(
    [
        [0.0, 0, 0, 0],
        [0.3, 0, 0, 0],
        [1.1, 15, 0, 0],
        [1.4, 15, 0, 0],
        [2.4, 0, 15, 0],
        [2.7, 0, 15, 0],
        [3.5, 0, 0, 0],
        [3.8, 0, 0, 0],
        [4.2, 0, 0, LEAN],
        [5.8, 0, 0, LEAN],
        [6.2, 0, 0, 0],
        [6.5, 0, 0, 0],
    ]
)

SHOWN = {"N": (1, 2), "mNm": (1e3, 1), "ms": (1e3, 0), "mm": (1e3, 2), "deg": (180 / math.pi, 2), "%": (100, 0)}
ROWS = [
    ("noise", "wrench, noise", ("N", "mNm"), NOISE, "pass the mean over the period, not one sample"),
    ("weight", "wrench, weight left", ("N", "mNm"), WEIGHT, "com of the hand and of the part"),
    ("roll", "wrench, rolling lean", ("N", "mNm"), ROLL, "mass, com, cables, friction in the joints"),
    ("late", "pose, behind", ("ms",), LATE, "the part would land hard: gains or lookahead of the servos"),
    ("off", "pose, off in the end", ("mm", "deg"), OFF, "gravity torques, payload"),
    ("twist", "twist, off the poses", ("%", "%"), TWIST, "axes of the base, m/s and then rad/s"),
]


@dataclass
class Check:
    """What `check` saw, in SI units; `print` shows it in a table with the limits. Pairs are force and torque, or way and angle."""

    noise: tuple[float, float]
    """standard deviation of the wrench, as in samples of 1 ms: `FloatingHand` has 0.05 N"""
    weight: tuple[float, float]
    """still in the wrench, below zero when too much was taken off, and the torque that goes with it"""
    roll: tuple[float, float]
    """what rolling the lean adds to the wrench, below 40 Hz"""
    late: float
    """s from a command until the hand is there"""
    off: tuple[float, float]
    """between the hand and the last command, at rest"""
    twist: tuple[float, float] | None
    """its error against the poses, linear and angular, as a part of what they say; None if it is not given"""
    opening: float | None
    joints: int
    """how many are in `q`"""
    stopped: str
    """why it did not go on to the end"""
    look: dict[str, str]
    """what is not good enough, by the names above, and what to look at"""

    @property
    def ok(self) -> bool:
        return not (self.stopped or self.look)

    def __str__(self):
        lines = [f"stopped: {self.stopped}"] if self.stopped else []
        for name, title, units, limits, _ in ROWS:
            value, word, line = getattr(self, name), self.look.get(name, "ok"), f"{title:<22}"
            if value is None:
                word = "not given"
            elif not np.isnan(value).any():
                for v, most, unit in zip(np.atleast_1d(value), limits, units):
                    k, n = SHOWN[unit]
                    line += f"{v * k:>z7.{n}f} of {most * k:g} {unit}".ljust(19)
                line = line.ljust(60)
            lines.append(line + word)
        width = "not given, a part that slips goes unnoticed" if self.opening is None else f"{1e3 * self.opening:7.2f} mm"
        q = f"{self.joints:7d}" if self.joints else "not given, only `thread` needs it"
        return "\n".join([*lines, f"{'opening':<22}{width}", f"{'q, joints':<22}{q}"])


def check(robot: Robot, *, tip: float | ArrayLike) -> Check:
    """See in free air whether the skills can work with this robot.

        found = hw.check(robot, tip=0.045)
        print(found)            # one line for everything, "ok" or what to look at
        found.ok

    Moves the hand for 6.5 s through `read` and `write`, as a skill does: stands still, turns by 15 degrees about x and about
    y, leans by 3 degrees and rolls the lean round. Start with the part in the hand and 10 cm of air around both; the end of
    the part, `tip`, stays where it is. Ends early when the hand is 10 mm or 6 degrees off its way, or feels 30 N.

    What it can not see is a wrong sign or wrong axes of a wrench whose weight is off already, that one is zero either way. Push
    with a finger against the finger tips of the hand and `wrench[2]` goes below zero; a skill that notices ends with the
    reason `wrench_sign`.
    """
    period = _options(robot, {})["period"]
    ms = round(1e3 * period, 6)
    if not 1 <= ms <= 10 or ms % 1:
        raise ValueError(f"period = {period}: seconds, a whole number of milliseconds from 0.001 to 0.01")
    return _drive(robot, _Moves(_end(tip), period))


class _Moves:
    """The way of `check`, as a task for the loop of the skills."""

    def __init__(self, tip, period):
        t = np.arange(round(WAY[-1, 0] / period)) * period
        leg = np.interp(t, WAY[:, 0], np.arange(len(WAY)))
        leg = leg // 1 + np.sin(np.pi / 2 * (leg % 1)) ** 2
        x, y, wide = (np.radians(np.interp(leg, np.arange(len(WAY)), c)) for c in WAY.T[1:])
        self._lean = lean = x + 1j * y + wide * np.exp(2j * np.pi * t / ROUND)
        self._feels = wide > 0
        half, o = np.abs(lean) / 2, np.zeros(len(t))
        s = np.sinc(half / np.pi) / 2
        self._goal = np.stack([o, o, o, np.cos(half), s * lean.real, s * lean.imag, o], 1)

        self._tip, self._period = np.array(tip, float), period
        self._way = np.array([matrix(g) for g in self._goal]) @ np.linalg.inv(matrix(tip))
        rate = np.gradient(self._way, period, axis=0)
        spin = rate[:, :3, :3] @ self._way[:, :3, :3].transpose(0, 2, 1)
        self._rate = np.stack([*rate[:, :3, 3].T, spin[:, 2, 1], spin[:, 0, 2], spin[:, 1, 0]], 1)

        self._sent, self._seen = np.full((2, len(t), 4, 4), np.nan)
        self._felt, self._told = np.full((2, len(t), 6), np.nan)
        self._n, self._last, self._here, self.result = 0, None, None, None

    @property
    def done(self):
        return self.result is not None

    def _part(self, start, end):
        return slice(round(start / self._period), round(end / self._period))

    def tick(self, state: State) -> Command:
        if self.done:
            return self._last
        self._here = _core.pose(state.pose)
        i, here = self._n, matrix(self._here)
        if i == 0:
            self._first, self._still = state, hold(state)
            self._frame = here @ matrix(self._tip)
            self._at = np.array(_core.pose(self._frame))
        sent = self._frame @ self._way[i]
        self._sent[i], self._seen[i], self._felt[i] = sent, here, _six(state.wrench, "wrench")
        if state.twist is not None:
            self._told[i] = _six(state.twist, "twist")
        rest = self._part(0.05, 0.3)
        if i == rest.stop:
            self._still = replace(self._still, zero=self._felt[rest].mean(0))
        self._last = replace(
            self._still,
            pose=np.array(_core.pose(sent)),
            twist=(self._rate[i].reshape(2, 3) @ self._frame[:3, :3].T).ravel(),
            frame=self._at,
            tip=self._tip,
            goal=self._goal[i],
            stiffness=FEEL if self._feels[i] else self._still.stiffness,
            first=i == 0,
        )
        self._n += 1
        way, angle = _apart(here, sent)
        force = np.linalg.norm(self._felt[i, :3] - self._felt[0, :3])
        stopped = ""
        if way > LOST[0] or angle > LOST[1]:
            stopped = f"the hand stands {1e3 * way:.0f} mm and {math.degrees(angle):.0f} deg from where it should be"
        elif force > HIT:
            stopped = f"{force:.0f} N in free air, something is in the way or the wrench is not true"
        if stopped or self._n == len(self._way):
            self.result = self._judge(stopped)
        if stopped:
            self._last = hold(state, self._last)
        return self._last

    def stop(self):
        return _stop(self._here, self._last)

    def _judge(self, stopped):
        wrench, turn = self._felt, self._seen[:, :3, :3]
        rest = wrench[self._part(0.05, 0.3)]
        noise = np.diff(rest, axis=0).std(0).reshape(2, 3).max(1) * (500 * self._period) ** 0.5

        a, *b = self._part(0.15, 0.3), self._part(1.25, 1.4), self._part(2.55, 2.7)
        load = np.array([wrench[s].mean(0) - wrench[a].mean(0) for s in b])
        moved = np.array([turn[s].mean(0) - turn[a].mean(0) for s in b])
        share = np.linalg.norm(moved, axis=(1, 2)) / 2**0.5
        weight = (np.linalg.norm(load.reshape(2, 2, 3), axis=2) / share[:, None]).max(0)
        up = moved[:, 2]
        if (load[:, :3] * up).sum() > 0:
            weight[0] *= -1

        rolls = self._part(4.2, 5.8)
        zero = wrench[self._part(3.65, 3.8)].mean(0)
        roll = np.maximum(_slow(wrench[rolls] - zero, self._period) - _slow(rest - rest.mean(0), self._period), 0)

        tip = np.linalg.inv(self._frame) @ self._seen[rolls] @ matrix(self._tip)
        lean = tip[:, 2, 1] + 1j * tip[:, 0, 2]
        follows = (lean * self._lean[rolls].conj()).mean() / math.radians(LEAN) ** 2
        late = -np.angle(follows) / (2 * np.pi) * ROUND

        off = _apart(self._seen[self._part(6.3, 6.5)].mean(0), self._sent[-1])
        twist = None if self._first.twist is None else self._twist()
        found = {"noise": noise, "weight": weight, "roll": roll, "late": [late], "off": off, "twist": twist}

        look = {}
        for name, _, _, limits, hint in ROWS:
            if found[name] is None:
                continue
            if np.isnan(found[name]).any():
                look[name] = "not measured"
            elif (np.abs(found[name]) > limits).any():
                look[name] = hint
        if (rest == rest[0]).all():
            look["noise"] = "it never changes: is the sensor on?"
        if abs(weight[0]) > WEIGHT[0]:
            more = "more" if weight[0] > 0 else "less"
            look["weight"] = f"{abs(weight[0]) / 9.81:.2f} kg {more} than told, or the axes or the sign of the raw wrench"
        if abs(follows) < 0.5:
            look["late"] = f"it leans by {LEAN * abs(follows):.1f} instead of {LEAN} degrees"

        pairs = {k: v if v is None else tuple(float(x) for x in v) for k, v in found.items()}
        opening, q = self._first.opening, self._first.q
        return Check(**pairs | {"late": float(late)}, opening=opening, joints=0 if q is None else len(q), stopped=stopped, look=look)

    def _twist(self):
        n = round(0.05 / self._period)
        p = self._seen[::n]
        turned = np.cross(p[:-1, :3, :3], p[1:, :3, :3], axis=1).sum(2) / 2
        true = np.hstack([np.diff(p[:, :3, 3], axis=0), turned]) / (n * self._period)
        wrong = self._told[: n * len(true)].reshape(-1, n, 6).mean(1) - true
        return np.linalg.norm(wrong.reshape(-1, 2, 3), axis=(0, 2)) / np.linalg.norm(true.reshape(-1, 2, 3), axis=(0, 2))


def _six(x, name):
    a = np.asarray(x, float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError(f"State.{name}: expected 6 finite numbers, not {x}")
    return a


def _apart(a, b):
    """m and rad between two poses."""
    turn = np.linalg.norm(a[:3, :3] - b[:3, :3]) / 8**0.5
    return np.linalg.norm(a[:3, 3] - b[:3, 3]), 2 * np.arcsin(np.minimum(turn, 1))


def _slow(wrench, period):
    """rms of force and torque below 40 Hz, more of it does not get into a skill."""
    f = np.abs(np.fft.rfft(wrench, axis=0)[: round(40 * period * len(wrench)) + 1] / len(wrench)) ** 2
    return np.sqrt((2 * f.sum(0) - f[0]).reshape(2, 3).sum(1))
