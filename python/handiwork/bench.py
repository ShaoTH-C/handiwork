"""Seeded trials over a grid of conditions, one JSON line per trial."""

import itertools
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from .scene import build, clearance_of, load
from .sim import skill_of, tuned
from .trial import FRICTION, LIMIT, PERIOD, run

ERROR = (1e-3, 2.5e-3, 5e-3, 7.5e-3, 12.5e-3)
GRID = {
    "insert": {"clearance": (1e-3, 5e-4, 2.5e-4, 1e-4, 5e-5), "camera_error": ERROR},
    "mesh": {"camera_error": (2.5e-3, 5e-3, 7.5e-3)},
    "thread": {"camera_error": (2.5e-3, 5e-3, 1e-2)},
}
USUAL = {
    "robot": "panda",
    "search": "belief",
    "clearance": None,
    "camera_error": 5e-3,
    "friction": FRICTION,
    "noise": 1.0,
    "misfit": 0.0,
    "tilt": 0.0,
    "period": None,
    "delay": 0,
    "limit": LIMIT,
    "tuning": None,
}


def key(c, seed):
    """What a trial was about, as something to look up; rows of an older version have fewer conditions."""
    c = USUAL | {"period": PERIOD[c.get("robot", "panda")]} | c
    return json.dumps([float(x) if isinstance(x, int) else x for x in (*(c[k] for k in USUAL), seed)], sort_keys=True)


def attempt(job, usual, c, seed):
    asked = {k: v for k, v in c.items() if v != usual[k] or k in ("robot", "search", "camera_error")}
    return run(job, seed, scatter=True, log=False, **asked)


def trial(job, usual, c, seed):
    try:
        row = attempt(job, usual, c, seed).row()
    except BaseException as e:  # a panic of the core is no Exception, and a failed trial like any other
        if isinstance(e, KeyboardInterrupt):
            raise
        row = {"seed": seed, "ok": False, "claimed": False, "attempts": 0, "reason": "fault", "note": f"{type(e).__name__}: {e}"[:300]}
    return row | {k: v for k, v in c.items() if v is not None}


def bench(job, trials=100, first=1001, limit=LIMIT, procs=2, minutes=None, out="bench/out", **conditions):
    """Trials of a job in every cell of the grid, appended to OUT/JOB.jsonl, or OUT/JOB-ROBOT.jsonl for another robot than the Panda.

    Returns how many are left after `minutes`; a second call goes on where the first one stopped.

    conditions: lists of robot, search, clearance, camera_error, friction, noise, misfit, tilt, period and delay, as for
        `run`, and one `tuning` as for `Bench`. What is not given comes from GRID, or is as usual
    """
    name, grid = Path(job).stem, GRID.get(Path(job).stem, {})
    job = load(job)
    goals = job.get("goals") or build(job["scene"]).manifest["goals"]
    own, skill = clearance_of(job["scene"], goals[0]), skill_of(goals)
    if wrong := conditions.keys() - USUAL.keys():
        raise ValueError(f"bench: unknown condition {', '.join(sorted(wrong))}, expected {', '.join(USUAL)}")
    given = {k: v if isinstance(v, (list, tuple)) else [v] for k, v in conditions.items() if v is not None}
    axes = {k: [v] for k, v in USUAL.items()} | {"clearance": [own], "limit": [float(limit)]} | grid | given
    for what, robots in (("tuning", {"panda"}), ("period", {"hand"}), ("delay", PERIOD.keys() - {"panda"})):
        if given.get(what, [None]) != [None] and not robots.issuperset(axes["robot"]):
            raise ValueError(f"bench: {what} is for {', '.join(r for r in PERIOD if r in robots)}")
    cells = [dict(zip(axes, x)) for x in itertools.product(*axes.values())]
    cells = [c | {"period": c["period"] or PERIOD[c["robot"]], "tuning": tuned(skill, c["search"], c["tuning"])} for c in cells]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {r: out / f"{name}{'' if r == 'panda' else '-' + r}.jsonl" for r in axes["robot"]}
    done = set()
    for p in paths.values():
        for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else ():
            r = json.loads(line)
            done.add(key(r, r["seed"]))
    todo = [(c, s) for s in range(first, first + trials) for c in cells if key(c, s) not in done]

    def usual(c):
        return USUAL | {"clearance": own, "period": PERIOD[c["robot"]], "tuning": tuned(skill, c["search"])}

    # one step in each cell, what can not be built is said here and not by a hundred trials
    for c in {id(c): c for c, _ in todo}.values():
        attempt(job, usual(c), c | {"limit": 1e-3}, first)
    total, start, slowest, good, n = len(todo), time.monotonic(), 0.0, 0, 0
    os.environ |= {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with ProcessPoolExecutor(procs) as pool:
        running = {}
        while todo or running:
            left = 60 * (minutes or 1e9) - (time.monotonic() - start)
            while todo and len(running) < procs and left > 2 * slowest + 5:
                c, seed = todo.pop(0)
                running[pool.submit(trial, job, usual(c), c, seed)] = time.monotonic()
            if not running:
                break
            for x in wait(running, return_when=FIRST_COMPLETED).done:
                slowest = max(slowest, time.monotonic() - running.pop(x))
                row = x.result() | {"skill": name}
                with paths[row["robot"]].open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(row) + "\n")
                n += 1
                good += row["ok"]
    spent = time.monotonic() - start
    where = ", ".join(map(str, paths.values()))
    print(f"{where}: {n} of {total} trials in {spent:.0f} s, {good} good, {len(todo)} left, the slowest took {slowest:.1f} s")
    return len(todo)
