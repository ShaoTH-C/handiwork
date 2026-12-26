"""A job from start to end on any of the simulated robots, judged by the true poses."""

import math
from collections import deque
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from . import _core
from .hand import FloatingHand
from .parts import Bolt, Peg, mates
from .scene import clearance_of, load, scattered, scene_of
from .sim import SKILL, Bench, Log, leaned, skill_of, tuned
from .skills import Trace, insert, mesh, thread
from .stage import Unstable

PERIOD = {"panda": 1e-3, "hand": 2e-3, "ur5e": 2e-3, "ur5e-pose": 2e-3}
CALL = {"inserted": insert, "meshed": mesh, "threaded": thread}
FRICTION = 0.3
LIMIT = 90.0  # s


@dataclass
class Run:
    """How a job went. Lengths in m; time and path count from the first hover over the feature."""

    skill: str
    seed: int
    robot: str
    search: str
    clearance: float | None
    camera_error: float
    friction: float
    noise: float
    misfit: float
    tilt: float
    period: float
    delay: int
    limit: float
    """s of simulated time that it had"""
    tuning: dict | None
    """lean in rad, ahead, pitch in m and speed in m/s of a blind search"""
    offset: list
    """x and y by which the first camera frame was wrong about the feature"""
    ok: bool
    """by the true poses"""
    claimed: bool
    """what the skill says"""
    time: float
    path: float
    peak_force: float
    rolls: int
    """turns of the lean until it was found"""
    attempts: int
    reason: str
    """why it failed"""
    events: list = field(default_factory=list, repr=False)
    """when which skill began, changed its phase and ended: dicts with t, kind, skill, detail and why"""
    log: Log | Trace | None = field(default=None, repr=False)

    def row(self):
        """Everything but the events and the log."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.repr}

    def __str__(self):
        end = f"done in {self.time:.2f} s" if self.ok else f"failed after {self.time:.2f} s ({self.reason or 'claimed, but not there'})"
        return f"{self.skill}, seed {self.seed}: {end}, path {self.path * 1e3:.1f} mm, peak force {self.peak_force:.1f} N"


class Late:
    """A robot that does what it was told `delay` periods ago."""

    def __init__(self, robot, delay):
        self.robot, self.line = robot, deque(maxlen=delay + 1)
        self.period, self.wrist, self.read = robot.period, robot.wrist, robot.read

    def write(self, command):
        self.line.append(command)
        self.robot.write(self.line[0])


def run(
    job: str | Path | dict | Bench,
    seed: int | None = None,
    *,
    robot: str = "panda",
    limit: float = LIMIT,
    log: bool | None = None,
    **options,
) -> Run:
    """Do a job in the simulation, until it is done or `limit` seconds of simulated time are over.

    job, seed: as for `Bench`, or a Bench of your own that has its seed and its options already
    robot: "panda" is the whole cell with camera, picking and planning, its options are those of `Bench`. The others start with
        the part in the hand above its mate and run nothing but `insert`, `mesh` or `thread`: "hand" is a `FloatingHand`,
        "ur5e" an arm that takes torques, "ur5e-pose" one that takes poses. Their options are search, clearance, camera_error,
        friction, noise, misfit, tilt, scatter, `delay` in periods and, for the hand, `period` in s
    log: keep the course of it in the result, which is what happens if you do not say
    """
    if isinstance(job, Bench):
        given = {"seed": seed, "log": log, "robot": None if robot == "panda" else robot} | options
        if idle := [k for k, v in given.items() if v is not None]:
            raise TypeError(f"{', '.join(idle)}: too late for a Bench that is made, give it to Bench(...)")
        return _cell(job, limit)
    seed, log = 1 if seed is None else seed, log is not False
    if robot == "panda":
        return _cell(Bench(job, seed, log=log, **options), limit)
    if robot not in PERIOD:
        raise ValueError(f"robot = {robot!r}: it is one of {', '.join(PERIOD)}")
    return _led(job, seed, robot, limit, log, **options)


def _robot(name, *args, **options):
    if name == "hand":
        return FloatingHand(*args, **options)
    from .ur5e import UR5e

    return UR5e(*args, poses=name == "ur5e-pose", **options)


def _led(
    job,
    seed,
    name,
    limit,
    log,
    *,
    search=None,
    clearance=None,
    camera_error=None,
    friction=None,
    noise=1.0,
    misfit=0.0,
    tilt=0.0,
    scatter=False,
    delay=0,
    **options,
):
    if delay != int(delay) or delay < 0:
        raise ValueError(f"delay = {delay}: whole periods, 0 or more")
    if "period" in options and name != "hand":
        raise ValueError(f"period is for the hand, that of {name} is {PERIOD[name]} s")
    job = load(job)
    if job.get("disturb"):
        raise ValueError(f"disturb is for the panda, nobody pushes {name}")
    known = {"search": "belief", "camera_error": 5e-3} | job.get("options", {})
    search, band = search or known["search"], known["camera_error"] if camera_error is None else camera_error
    scene, rng = scene_of(job, clearance, friction), np.random.default_rng([seed, 1])
    # the hand closed where the camera saw the part
    slip = min(band, 5e-3)
    offset = [rng.uniform(-slip, slip), rng.normal(0, 0.3e-3), rng.uniform(-1e-3, 1e-3)]
    robot = _robot(name, scattered(scene, seed) if scatter else scene, seed=seed, noise=noise, offset=offset, **options)
    if len(robot.goals) > 1:
        raise ValueError(f"{len(robot.goals)} goals: {name} starts with one part in the hand, only the panda goes for the next one")
    goal, feature = robot.goals[0], robot.feature()
    rows = _core.Camera(robot.manifest_json, band, seed).observe(robot.truth().ravel().tolist())
    rows = np.reshape(leaned(rows, tilt, seed) if tilt else rows, (-1, 8))
    at = next(r[1:] for r in rows if r[0] == 100 + feature["id"])
    wrong = at[:2] - robot.mate()[:2, 3]
    part, mate = mates(robot, goal["part"])
    if misfit and isinstance(part, Peg):
        part = replace(part, radius=part.radius + misfit)
    elif misfit:
        old = mate.tip_radius or 0.5 * mate.d - 0.6134 * mate.pitch if isinstance(mate, Bolt) else mate.radius
        mate = replace(mate, **{"tip_radius" if isinstance(mate, Bolt) else "radius": old + misfit})
    reason, done, peak = "", None, 0.0
    try:
        done = CALL[goal["pred"]](
            Late(robot, delay),
            part,
            mate,
            at,
            tip=robot.tip,
            error=max(band, 1e-4),
            axial_error=2e-3,
            grip_sigma=(max(slip, 1e-3) / math.sqrt(3), 0.3e-3),
            search=search,
            limit=limit,
            log=log,
        )
    except Unstable:
        reason = "sim_unstable"
    ok, hover = done is not None and all(robot.judge()), 0.0
    if done:
        peak, reason = done.peak_force, done.reason
        hover = next((e["t"] for e in done.events if e["detail"] == "bias"), 0.0)
    return Run(
        skill=SKILL[goal["pred"]],
        seed=seed,
        robot=name,
        search=search,
        clearance=clearance_of(robot.spec, goal),
        camera_error=band,
        friction=robot.spec.get("friction", FRICTION),
        noise=noise,
        misfit=misfit,
        tilt=tilt,
        period=robot.period,
        delay=delay,
        limit=limit,
        tuning=tuned(SKILL[goal["pred"]], search),
        offset=wrong.round(6).tolist(),
        ok=ok,
        claimed=done is not None and done.ok,
        time=round((done.time if done else robot.d.time) - hover, 4),
        path=round(done.path if done else 0.0, 6),
        peak_force=round(peak, 2),
        rolls=done.rolls if done else 0,
        attempts=done.attempts if done else 0,
        reason=reason,
        events=done.events if done else [],
        log=done.log if done else None,
    )


def _cell(b, limit):
    offset, hover, last, path, peak, rolls, attempts = None, None, 0.0, 0.0, 0.0, 0, 0
    reason, events, done = "timeout", [], None
    while b.d.time < limit:
        if not b.tick():
            reason = "sim_unstable"
            break
        if offset is None:
            row = next(r for r in np.reshape(b.seen, (-1, 8)) if r[0] == 100 + b.feature()["id"])
            offset = (row[1:3] - b.mate()[:2, 3]).round(6).tolist()
        tel = b.tel
        if tel[1] >= 3:
            if tel[56] > 0 and hover is None:
                hover = b.d.time
            path += tel[56] - last if tel[56] >= last else tel[56]
            last = tel[56]
            rolls, attempts = max(rolls, int(tel[55])), max(attempts, int(tel[30]))
            if hover is not None:
                peak = max(peak, math.hypot(*tel[5:8]))
        if b.n % 50 == 0:
            events += b.events()
            if b.pushes or b.status() == "running":
                done = None
            elif done is None:
                done = b.n
            elif b.n >= done + 200:
                reason = ""
                break
    events += b.events()
    claimed = b.status() == "success" and reason != "sim_unstable"
    if claimed:
        reason = ""
    elif not reason:
        reason = next((e["detail"] for e in reversed(events) if e["kind"] == "skill_end" and e["detail"] != "success"), "")
    end = b.d.time if done is None else 1e-3 * done
    return Run(
        skill=skill_of(b.goals),
        seed=b.seed,
        robot="panda",
        search=b.options["search"],
        clearance=clearance_of(b.spec, b.goals[0]),
        camera_error=b.band,
        friction=b.spec.get("friction", FRICTION),
        noise=b.noise,
        misfit=b.misfit,
        tilt=b.tilt,
        period=1e-3,
        delay=0,
        limit=limit,
        tuning=b.tuning,
        offset=offset,
        ok=reason != "sim_unstable" and all(b.judge()),
        claimed=claimed,
        time=round(end - (hover or 0.0), 4),
        path=round(path, 6),
        peak_force=round(peak, 2),
        rolls=rolls,
        attempts=attempts,
        reason=reason,
        events=events,
        log=b.log,
    )
