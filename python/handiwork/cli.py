"""handiwork run | bench | report"""

import argparse
import json
import math
import sys
from pathlib import Path

from . import JOBS, Bench, run
from .sim import SEARCH
from .trial import LIMIT, PERIOD


def mm(text):
    return round(float(text) * 1e-3, 9)


def radians(text):
    return round(math.radians(float(text)), 9)


def told(o, *names):
    """Those of the options that were given."""
    return {n: getattr(o, n) for n in names if getattr(o, n) is not None}


def tuning(o):
    return told(o, "lean", "ahead", "pitch", "speed") or None


def do_run(o):
    options = told(o, "search", "clearance", "camera_error", "friction", "noise", "misfit", "tilt")
    if o.robot != "panda":
        if o.record:
            raise ValueError("--record keeps what the engine of the Panda gets and gives")
        if tuning(o):
            raise ValueError("--lean, --ahead, --pitch and --speed are for the panda")
        r = run(
            o.job, o.seed, robot=o.robot, limit=o.limit, log=False, scatter=o.scatter, **options, **told(o, "period", "delay")
        )
    else:
        if o.period or o.delay:
            raise ValueError("--period and --delay are for the other robots")
        b = Bench(o.job, o.seed, scatter=o.scatter, log=bool(o.record), tuning=tuning(o), **options)
        r = run(b, limit=o.limit)
        if o.record:
            b.save(o.record)
    print(json.dumps(r.row()) if o.json else r)
    return 0 if r.ok else 1


def do_bench(o):
    from .bench import bench

    names = ("robot", "search", "clearance", "camera_error", "friction", "noise", "misfit", "tilt", "period", "delay")
    left = bench(o.job, o.trials, o.first, o.limit, o.procs, o.minutes, o.out, tuning=tuning(o), **told(o, *names))
    return 3 if left else 0


def do_report(o):
    from .report import report

    report(o.dir, o.figures)
    return 0


def conditions(p, many):
    """What makes a trial harder, one value of each to run and lists to compare."""
    n = {"nargs": "+"} if many else {}
    p.add_argument(
        "--robot",
        choices=PERIOD,
        **({"nargs": "+"} if many else {"default": "panda"}),
        help="panda if not given; the others start with the part in the hand",
    )
    p.add_argument("--search", choices=SEARCH, **n)
    p.add_argument("--clearance", type=mm, metavar="MM", help="per side, else that of the job", **n)
    p.add_argument("--error", type=mm, metavar="MM", dest="camera_error", help="largest camera error on x and on y", **n)
    p.add_argument("--friction", type=float, metavar="MU", help="of parts and board, else 0.3", **n)
    p.add_argument("--noise", type=float, metavar="FACTOR", help="on the noise of the force sensor", **n)
    p.add_argument(
        "--misfit", type=mm, metavar="MM", help="the skill takes the peg, the shaft or the bolt for this much thicker in radius", **n
    )
    p.add_argument("--tilt", type=radians, metavar="DEG", help="how wrong the camera is about the way the face looks, at most", **n)
    p.add_argument("--period", type=mm, metavar="MS", help="between two commands, for the hand", **n)
    p.add_argument("--delay", type=int, metavar="PERIODS", help="until a command takes effect, not for the panda", **n)
    p.add_argument("--lean", type=radians, metavar="DEG", help="of the spiral and the Lissajous figure")
    p.add_argument("--ahead", action=argparse.BooleanOptionalAction, help="keep the low side of the lean ahead, or roll it")
    p.add_argument("--pitch", type=mm, metavar="MM", help="between their turns")
    p.add_argument("--speed", type=mm, metavar="MM/S", help="along them")


def parser():
    a = argparse.ArgumentParser(prog="handiwork", description="Assembly skills on simulated robots. Lengths in mm.")
    sub = a.add_subparsers(metavar="COMMAND", required=True)
    jobs = f"{', '.join(JOBS)} or a .json file"

    r = sub.add_parser("run", help="do one job")
    r.set_defaults(do=do_run)
    r.add_argument("job", help=jobs)
    r.add_argument("--seed", type=int, default=1)
    conditions(r, many=False)
    r.add_argument("--limit", type=float, default=LIMIT, metavar="S", help="simulated seconds, %(default)s")
    r.add_argument("--scatter", action="store_true", help="move board and parts by the seed")
    r.add_argument("--json", action="store_true", help="one line of JSON")
    r.add_argument("--record", metavar="PATH", help="write senses and commands to PATH.json and PATH.f64")

    b = sub.add_parser("bench", help="many seeded trials, more of them when called again")
    b.set_defaults(do=do_bench)
    b.add_argument("job", help=jobs)
    b.add_argument("--trials", type=int, default=100, help="per cell, %(default)s")
    b.add_argument("--first", type=int, default=1001, metavar="SEED", help="%(default)s")
    conditions(b, many=True)
    b.add_argument("--limit", type=float, default=LIMIT, metavar="S", help="simulated seconds per trial, %(default)s")
    b.add_argument("--procs", type=int, default=2, help="%(default)s")
    b.add_argument("--minutes", type=float, help="stop after that long, with exit code 3 when trials are left")
    b.add_argument("--out", type=Path, default=Path("bench/out"), metavar="DIR", help="%(default)s")

    t = sub.add_parser("report", help="tables and figures of the trials")
    t.set_defaults(do=do_report)
    t.add_argument("dir", type=Path, nargs="?", default=Path("bench/out"), help="%(default)s")
    t.add_argument("--figures", type=Path, metavar="DIR", help="draw them, with matplotlib")
    return a


def main(argv=None):
    a = parser()
    o = a.parse_args(argv)
    try:
        return o.do(o)
    except (ValueError, OSError) as e:
        print(f"handiwork: {e}", file=sys.stderr)
        return 2
