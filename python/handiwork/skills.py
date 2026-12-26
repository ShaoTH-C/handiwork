"""`insert`, `mesh` and `thread` on any robot, and the same three without their loop."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from .parts import Bolt, Gear, Hole, Nut, Peg, Shaft, _gear, _nut, _peg
from .robot import Command, Robot, State

STEEP = math.radians(30)


@dataclass
class Trace:
    """One row per period, poses as x y z and a quaternion with w first."""

    t: np.ndarray
    tool: np.ndarray
    """pose of the tool in the base"""
    reference: np.ndarray
    """where the skill wanted it"""
    tip: np.ndarray
    """pose of the part's end seen from the mate"""
    wrench: np.ndarray
    """force and moment on the part about its end, axes of the mate"""
    sigma: np.ndarray
    """standard deviation of where the mate is felt to be, m; nan before the first touch"""


@dataclass
class Result:
    """How it went, and what makes the skill think so.

    skill: insert, mesh or thread
    ok, reason: whether the part is in, and if not, why it stopped
    time: s from the first step to the last, with the way there and back up
    path: m that the end of the part went over the face to find the mate
    peak_force: N, the most that the part felt from the moment above the mate on, behind a low-pass of 40 Hz. A knock of a few
        milliseconds is two to four times as hard as it says
    depth: m, end of the part below the face when it stood still
    depth_error: m, how far off that can be: 0.3 mm once the part has stood on the face. One that went straight in is measured
        from `at`, so there it is `axial_error`
    force: N along the axis at that moment
    at, sigma: the mate in the base as it was felt, and the standard deviation of its x and y in m. Where the part sat between
        the fingers is felt at the same time and never quite known, along x of the tool that can be a millimetre: look at
        `sigma` before you teach a pose from `at`
    offset: m, x and y along the axes of the tool. The end of the part was at `tip` plus this
    rolls: turns of the lean until the mate was found
    attempts: how often it began to look for it
    events: every change of phase, dicts with t, kind, skill, detail and why
    log: the `Trace` if it was asked for
    """

    skill: str
    ok: bool
    reason: str
    time: float
    path: float
    peak_force: float
    depth: float
    depth_error: float
    force: float
    at: np.ndarray
    sigma: float
    offset: np.ndarray
    rolls: int = 0
    attempts: int = 1
    events: list = field(default_factory=list, repr=False)
    log: Trace | None = field(default=None, repr=False)

    def __str__(self):
        x, y, z = self.at[:3]
        why = f"{self.reason}: {self.events[-1]['why']}" if self.events else self.reason
        end = f"done in {self.time:.2f} s at {x:.4f}, {y:.4f}, {z:.4f}" if self.ok else f"failed after {self.time:.2f} s, {why}"
        return f"{self.skill}: {end}; {1e3 * self.depth:.1f} mm deep, {self.force:.1f} N at the stop, peak {self.peak_force:.1f} N"


class Task:
    """One skill, a step per period, for a timer or a controller callback that you do not own:

        task = hw.Insert(peg, hole, at, tip=0.045, period=0.002)
        ...
        command = task.tick(state)      # once per period, until task.done

    `task.result` is None until then. After the end `tick` repeats the last command: to stand still where it ended. Of a skill
    that runs `phase`, `estimate`, `events` and `grid()` tell how far it is. A state that makes no sense, with a NaN in it for
    example, raises a ValueError: send `task.stop()` then.

    period: s between two steps, whole milliseconds from 1 to 10
    wrist: lowest and highest angle of the last joint in rad, only for `Thread`; None if it turns without end
    at, tip and the options are those of `insert`
    """

    _skill = ""
    _fits = ()
    _facts = None

    def __init__(
        self,
        part,
        mate,
        at: ArrayLike,
        *,
        tip: float | ArrayLike,
        error: float = 5e-3,
        axial_error: float = 1e-3,
        period: float = 1e-3,
        grip_sigma: tuple[float, float] = (3e-3, 0.3e-3),
        search: str = "belief",
        max_force: float = 60.0,
        limit: float = 60.0,
        speed: float = 0.15,
        open_time: float = 1.0,
        wrist: tuple[float, float] | None = None,
        log: bool = False,
    ):
        kinds = self._fits
        if not isinstance(part, kinds[0]) or not isinstance(mate, kinds[1]):
            got = f"{type(part).__name__} and {type(mate).__name__}"
            raise TypeError(f"{self._skill} takes a {kinds[0].__name__} and a {kinds[1].__name__}, in this order, not {got}")
        ms = round(1e3 * period)
        if not 1 <= ms <= 10 or abs(1e3 * period - ms) > 1e-6:
            raise ValueError(f"period = {period}: seconds, a whole number of milliseconds from 0.001 to 0.01")
        if not 1e-4 <= error <= 0.03:
            raise ValueError(f"error = {error}: metres, from 0.0001 to 0.03")
        if not 0 <= axial_error <= 0.05:
            raise ValueError(f"axial_error = {axial_error}: metres, at most 0.05")
        if len(grip_sigma) != 2 or not all(1e-5 <= s <= 0.03 for s in grip_sigma):
            raise ValueError(f"grip_sigma = {grip_sigma}: two standard deviations in metres, from 0.00001 to 0.03")
        if search not in ("belief", "spiral", "lissajous"):
            raise ValueError(f"search = {search!r}: it is one of belief, spiral, lissajous")
        if not 15 <= max_force <= 500:
            raise ValueError(f"max_force = {max_force}: N, from 15 to 500; the skills press with up to 13 N")
        if not 0 < limit <= 3600:
            raise ValueError(f"limit = {limit}: seconds, at most 3600")
        if not 0.02 <= speed <= 0.5:
            raise ValueError(f"speed = {speed}: m/s, from 0.02 to 0.5")
        if not 0.05 <= open_time <= 5:
            raise ValueError(f"open_time = {open_time}: seconds, from 0.05 to 5")
        facts, feature = type(self)._facts(part, mate)
        self.part, self.mate, self.period = part, mate, 1e-3 * ms
        self.at, self.tip = _face(at), _end(tip)
        spec = {
            "skill": self._skill,
            "part": facts,
            "feature": feature,
            "at": self.at,
            "tip": self.tip,
            "band": error,
            "axial": axial_error,
            "sigma": [float(s) for s in grip_sigma],
            "search": search,
            "max_force": max_force,
            "limit": limit,
            "speed": speed,
            "open_time": open_time,
        }
        if wrist is not None:
            spec["wrist"] = [float(a) for a in wrist]
        self.result: Result | None = None
        self._core = _core.Solo(json.dumps(spec), ms)
        self._wrist, self._events, self._n, self._last, self._here = wrist, [], 0, None, None
        self._rows = [] if log else None

    @property
    def done(self) -> bool:
        return self.result is not None

    @property
    def events(self) -> list[dict]:
        """Every change of phase so far: dicts with t, kind, skill, detail and why."""
        self._events += json.loads(self._core.drain_events())
        return self._events

    @property
    def phase(self) -> str:
        """What it is doing: hover, bias, touch, feel, level, push, release, and others for a gear and a nut."""
        return json.loads(self._core.report())["phase"]

    @property
    def estimate(self) -> tuple[np.ndarray, float]:
        """Pose of the mate in the base as far as it is felt by now, and its standard deviation in m."""
        r = json.loads(self._core.report())
        return np.array(r["hole"]), r["sigma"]

    def grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """x, y and p[y, x], the chance that the part fits with its end there, in the frame of `at`; None before the first touch."""
        return self._core.grid()

    def tick(self, state: State) -> Command:
        """One period: what the robot senses goes in, what it should do comes out."""
        if not isinstance(state, State):
            raise TypeError(f"expected a handiwork.State, not {type(state).__name__}")
        if self.done:
            return self._last
        self._here = _core.pose(state.pose)
        if self._n == 0:
            self._begin(state)
        turn = None if state.q is None or self._wrist is None else float(state.q[-1])
        x = np.array(self._core.step(state.pose, state.wrench, state.opening, state.twist, turn))
        self._last = c = Command(
            pose=x[:7],
            twist=x[7:13],
            frame=x[13:20],
            tip=x[20:27],
            goal=x[27:34],
            stiffness=x[34:40],
            press=None if math.isnan(x[40]) else float(x[40]),
            speed=float(x[41]),
            grip=float(x[42]),
            grip_force=float(x[43]),
            holding=bool(x[44]),
            zero=x[45:],
            first=self._n == 0,
        )
        if self._rows is not None:
            self._rows.append((self._n * self.period, *self._here, *x[:7], *self._core.state()))
        self._n += 1
        if self._core.status:
            self.result = self._end()
        return c

    def stop(self) -> Command:
        """Stand still where the last state with a pose saw the tool, the fingers as they are."""
        return _stop(self._here, self._last)

    def _begin(self, state):
        if self._skill == "thread" and state.q is None:
            raise ValueError("thread needs State.q: joint positions in rad, the last one turns the hand")
        if state.opening is not None and not -0.01 <= state.opening <= 0.5:
            raise ValueError(f"State.opening = {state.opening:g}: metres between the fingers")
        tool, at, tip = (_core.pose(p) for p in (state.pose, self.at, self.tip))
        far = math.dist(tool[:3], at[:3])
        if far > 2:
            raise ValueError(f"the tool is {far:.4g} m away from `at`: metres, and both in the base of the robot")
        axis = turned(tool[3:], turned(tip[3:], (0, 0, 1)))
        out = turned(at[3:], (0, 0, 1))
        lean = math.acos(max(-1.0, min(1.0, float(np.dot(axis, out)))))
        if lean > STEEP:
            raise ValueError(
                f"the part points {math.degrees(lean):.0f} degrees away from the way into the mate. z of `at` comes out of the "
                "face, z of the tool goes out of the hand, and a quaternion has w first"
            )

    def _end(self):
        r = json.loads(self._core.report())
        log = None
        if self._rows is not None:
            x = np.array(self._rows)
            log = Trace(t=x[:, 0], tool=x[:, 1:8], reference=x[:, 8:15], tip=x[:, 15:22], wrench=x[:, 22:28], sigma=x[:, 28])
        return Result(
            skill=self._skill,
            ok=r["ok"],
            reason=r["reason"] or "",
            time=r["time"],
            path=r["path"],
            peak_force=r["peak_force"],
            depth=r["depth"],
            depth_error=r["depth_error"],
            force=r["force"],
            at=np.array(r["hole"]),
            sigma=r["sigma"],
            offset=np.array(r["offset"]),
            rolls=r["rolls"],
            attempts=r["attempts"],
            events=self.events,
            log=log,
        )


class Insert(Task):
    __doc__ = (Task.__doc__ or "").replace("One skill", "`insert`", 1)
    _skill, _fits, _facts = "insert", (Peg, Hole), staticmethod(_peg)


class Mesh(Task):
    __doc__ = (Task.__doc__ or "").replace("One skill", "`mesh`", 1)
    _skill, _fits, _facts = "mesh", (Gear, Shaft), staticmethod(_gear)


class Thread(Task):
    __doc__ = (Task.__doc__ or "").replace("One skill", "`thread`", 1)
    _skill, _fits, _facts = "thread", (Nut, Bolt), staticmethod(_nut)


def turned(q, v):
    """v turned by the quaternion q."""
    u = np.asarray(q[1:])
    c = 2 * np.cross(u, v)
    return v + q[0] * c + np.cross(u, c)


def _face(at):
    at = np.asarray(at, float)
    if at.shape == (3,):
        at = np.append(at, [1.0, 0, 0, 0])
    try:
        return _core.pose(at)
    except ValueError as e:
        raise ValueError(f"at: {e}, or x y z alone for a face that looks up") from None


def _end(tip):
    if np.ndim(tip) == 0:
        if not 0 < tip < 0.5:
            raise ValueError(f"tip = {tip}: metres along z of the tool, from between the fingers to the end of the part")
        return [0.0, 0.0, float(tip), 0.0, 1.0, 0.0, 0.0]
    try:
        p = _core.pose(tip)
    except ValueError as e:
        raise ValueError(f"tip: {e}, or a distance along z of the tool") from None
    if not 0 < p[2] < 0.5:
        raise ValueError(f"tip: z = {p[2]:g}: metres in the tool, whose z goes out of the hand to the end of the part")
    if turned(p[3:], (0, 0, 1))[2] < 0:
        return p
    w, x, y, z = p[3:]
    return [*p[:3], -x, w, z, -y]


def hold(state: State, last: Command | None = None) -> Command:
    """Stay where the tool is, without pressing. The fingers stay as in `last`, or closed on the part.

    Make it once and repeat it: made anew in every period it gives way to whatever pushes.
    """
    here = np.array(_core.pose(state.pose))
    base = np.array([0.0, 0, 0, 1, 0, 0, 0])
    grip = (last.grip, last.grip_force, last.holding, last.zero) if last else (0.0, 60.0, True)
    return Command(here, np.zeros(6), base, base, here, np.array([2e3, 2e3, 2e3, 120, 120, 120]), None, 0.0, *grip)


def _stop(here, last):
    if here is None:
        raise RuntimeError("there was no state with a pose yet")
    return hold(State(here, np.zeros(6)), last)


def _halt(robot, command):
    """`write` looks at the state that `read` got, so with a bad one it takes a few more."""
    for _ in range(50):
        try:
            return robot.write(command)
        except ValueError:
            robot.read()


def _drive(robot, task):
    state = robot.read()
    try:
        while not task.done:
            robot.write(task.tick(state))
            state = robot.read()
        robot.write(task.tick(state))
    except BaseException:
        with contextlib.suppress(Exception):
            _halt(robot, task.stop())
        raise
    return task.result


def _options(robot, options):
    for name in ("period", "read", "write"):
        if not hasattr(robot, name):
            raise TypeError(f"{type(robot).__name__} has no `{name}`: see handiwork.Robot for what a robot needs")
    return {"period": robot.period, "wrist": getattr(robot, "wrist", None)} | options


def insert(robot: Robot, peg: Peg, hole: Hole, at: ArrayLike, *, tip: float | ArrayLike, **options) -> Result:
    """Put the peg that the robot holds into the hole, let go and come back up by 7 cm.

    Calls `robot.read()` and `robot.write(command)` in turn until it is done or knows why not, which takes some seconds: over
    the hole, down until the peg touches, find the hole by feel, upright, push, release. Start it with the peg in the hand
    somewhere above the hole, where a straight line leads to it. When the call returns or raises, the robot has been told to
    stand still.

    at: where the hole is as far as you know, in the base of the robot. x y z of the middle of its mouth if the face looks
        up, else a pose with z out of the face, in any of the forms of `State.pose`
    tip: how far the end of the peg is from the point between the fingers, in m along z of the tool, or its pose in the tool

    Options:
    error: the largest error of `at` in x and in y, 5e-3 m
    axial_error: the largest error along the axis, of `at` and `tip` together, 1e-3 m. Where the peg stands on the face it is
        measured, one that goes straight in is judged by this
    grip_sigma: how well x and y of `tip` are known, standard deviations in m, (3e-3, 0.3e-3): the fingers centre the part the
        way they close, across that it is wherever it was
    max_force: N on the part, above it the skill stops with the reason `overload`, 60
    limit: s, after it the skill stops with the reason `timeout`, 60
    speed: m/s at most on the way to the hole, 0.15, and twice that on the way back up. A slow first try: 0.03
    open_time: s that the fingers take to let go, 1.0. Only for a robot that does not say its `opening`: the hand waits this
        long before it goes up
    search: "belief", or to compare with it "spiral" or "lissajous"
    log: keep a `Trace` of every period in the result

    Reasons why it was not ok:
    wrench_sign, no_force: the peg stands on the face, and the wrench has the wrong sign or says nothing
    no_path: the hand is not where it was sent, or something is in the way: `tip` too short, `at` too low
    empty_grasp: the fingers are closed and nothing is between them
    slipped: the peg came out of the fingers, or they do not open
    lost: no hole within `error`, or one that is smaller than you said
    jammed, overload, timeout
    The last of `result.events` has it in words with the numbers.
    """
    return _drive(robot, Insert(peg, hole, at, tip=tip, **_options(robot, options)))


def mesh(robot: Robot, gear: Gear, shaft: Shaft, at: ArrayLike, *, tip: float | ArrayLike, **options) -> Result:
    """Put the gear that the robot holds onto the shaft, its teeth between those of the gear next to it.

    `at` is the middle of the shaft's end, `tip` leads to the middle of the bore on the lower side. The rest is as in `insert`.
    """
    return _drive(robot, Mesh(gear, shaft, at, tip=tip, **_options(robot, options)))


def thread(robot: Robot, nut: Nut, bolt: Bolt, at: ArrayLike, *, tip: float | ArrayLike, **options) -> Result:
    """Turn the nut that the robot holds onto the bolt until the thread carries it, with a new grip when the wrist runs out.

    `at` is the middle of the bolt's end, `tip` leads to the middle of the nut on its lower side. The robot needs `wrist` and
    `State.q`. The rest is as in `insert`, with one more reason: cross_thread, the nut got stuck while it was turned.
    """
    if not hasattr(robot, "wrist"):
        raise TypeError("thread needs `robot.wrist`: lowest and highest angle of the last joint in rad, None if it turns without end")
    return _drive(robot, Thread(nut, bolt, at, tip=tip, **_options(robot, options)))
