"""Settings for the spiral and the Lissajous curve, compared on seeds that no table uses.

A blind curve can run upright, with a lean that rolls as in the belief search, or with a lean whose low side stays ahead (Marvel,
Bostelman and Falco, ACM Computing Surveys 2018, 3.1.4). The setting with the most successes within 90 s wins, and of those the
fastest: one seed for all of them, three for the best quarter, six for the best tenth or best six, twenty for the best three.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

import handiwork as hw

LIMIT = 90.0
# clearance and camera error, mm
CELLS = {
    "insert": [(0.5, 5.0), (0.1, 5.0), (0.05, 2.5), (0.1, 12.5)],
    "mesh": [(0.5, 5.0), (0.5, 7.5)],
    "thread": [(0.15, 5.0), (0.15, 10.0)],
}
ROUNDS = [(1, 1, 1), (3, 0.27, 8), (6, 0.09, 6), (20, 0, 3)]  # seeds, the share of the settings that still takes part, and at least so many
# lean in degrees, 1 with its low side ahead, distance of the lines in clearances (upright) or mm (leaned), mm/s
UPRIGHT = [(0, 0, p, v) for p in (1, 1.5, 2) for v in (10, 20, 40)] + [(0, 0, 2, 5), (0, 0, 3, 10), (0, 0, 3, 20)]
ROLLING = [(3, 0, p, v) for p in (0.6, 1) for v in (3, 6, 12)] + [(3, 0, 1, 20), (3, 0, 1.5, 12), (3, 0, 1.5, 20)]
LINES = (0.8, 1.2, 1.6, 2.4)
AHEAD = [(a, 1, p, v) for a in (2, 3, 5) for p in LINES for v in (20, 40)] + [(a, 1, p, 12) for a in (3, 5, 7) for p in LINES]
AHEAD += [(7, 1, p, 20) for p in LINES] + [(a, 1, p, 28) for a in (5, 7) for p in (1.2, 1.6)]
AHEAD += [x for x in product((5, 7, 9), (1,), (2.4, 3.2, 4), (8, 12, 16)) if x not in AHEAD]
# a gear and a nut have few choices of their own
FEW = (
    [(0, 0, p, v) for p in (1.5, 2, 3) for v in (8, 15, 25)]
    + [(3, 0, 1.5, 20)]
    + [(a, 1, p, v) for a in (3, 5, 7) for p in (0.8, 1.6, 2.4) for v in (8, 14)]
)
SETTINGS = {
    "spiral": UPRIGHT + ROLLING + AHEAD,
    "lissajous": [(0, 0, 2, 10), (0, 0, 2, 20), (0, 0, 3, 10), (0, 0, 3, 20)]
    + [(3, 0, p, v) for p in (1, 1.5) for v in (12, 20)]
    + [(a, 1, p, v) for a in (3, 5, 7) for p in (1.2, 1.6, 2.4, 3.2) for v in (8, 12, 20)],
}


def trial(search, lean, ahead, pitch, speed, clearance, error, seed, job="insert"):
    pitch *= 1e-3 if lean else 1e-3 * clearance
    tuning = {"lean": math.radians(lean), "ahead": ahead, "pitch": pitch, "speed": 1e-3 * speed}
    r = hw.run(job, seed, search=search, clearance=1e-3 * clearance, camera_error=1e-3 * error, scatter=True, tuning=tuning, limit=LIMIT)
    return {"ok": r.ok and r.claimed, "false": r.claimed and not r.ok, "time": r.time, "path": r.path, "reason": r.reason}


def score(cells):
    """Smaller is better: share of failures, mean time."""
    share = np.mean([np.mean([r["ok"] for r in rs]) for rs in cells.values()])
    return 1 - share, np.mean([r["time"] if r["ok"] else LIMIT for rs in cells.values() for r in rs])


def ranked(rows, search, settings, seeds):
    """Those of `settings` that ran on the first `seeds`, the best one first."""
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        name, *setting, c, e, n = r["what"]
        if name == search and n <= seeds and tuple(setting) in settings:
            table[tuple(setting)][c, e].append(r)
    return sorted(table.items(), key=lambda kv: score(kv[1]))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("search", nargs="*", default=["spiral", "lissajous"], help="spiral, lissajous")
    a.add_argument("--job", choices=CELLS, default="insert")
    a.add_argument("--procs", type=int, default=2)
    a.add_argument("--minutes", type=float, default=1e9)
    a.add_argument("--out", type=Path, help="bench/out/tune-JOB.jsonl")
    a = a.parse_args()
    a.out = a.out or Path(f"bench/out/tune-{a.job}.jsonl")
    cells = CELLS[a.job]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    stop, shown = time.monotonic() + 60 * a.minutes, {s: [] for s in a.search}
    with ProcessPoolExecutor(a.procs) as pool, a.out.open("a") as f:
        left = {s: SETTINGS[s] if a.job == "insert" else FEW for s in a.search}
        most, before, table = {s: len(x) for s, x in left.items()}, 0, {}
        for seeds, share, least in ROUNDS:
            if before:
                left = {s: [x for x, _ in table[s][: max(least, round(share * most[s]))]] for s in a.search}
            done, before = {tuple(r["what"]) for r in rows}, seeds
            todo = [(s, *x, *c, n) for n in range(1, seeds + 1) for s in a.search for x in left[s] for c in cells]
            todo = [x for x in todo if x not in done]
            while todo and time.monotonic() < stop:
                now, todo = todo[: 4 * a.procs], todo[4 * a.procs :]
                for x in as_completed(jobs := {pool.submit(trial, *x, a.job): x for x in now}):
                    rows.append({"what": jobs[x]} | x.result())
                    f.write(json.dumps(rows[-1]) + "\n")
                    f.flush()
            table = {s: ranked(rows, s, set(left[s]), seeds) for s in a.search}
            for s in a.search:
                shown[s] = table[s] + [x for x in shown[s] if x[0] not in left[s]]
            if todo:
                break

    print("| search | lean | low side | lines | mm/s | " + " | ".join(f"{c:g} mm, +-{e:g}" for c, e in cells) + " | all | mean time |")
    print("|---" * (7 + len(cells)) + "|")
    for search in a.search:
        for (lean, ahead, pitch, speed), own in shown[search]:
            each = [f"{sum(r['ok'] for r in own[c])}/{len(own[c])}" for c in cells]
            side, lines = ("ahead" if ahead else "rolls", f"{pitch:g} mm") if lean else ("-", f"{pitch:g} clearances")
            lost, spent = score(own)
            what = f"| {search} | {lean:g} | {side} | {lines} | {speed:g} | " + " | ".join(each)
            print(what + f" | {100 * (1 - lost):.0f} % | {spent:.1f} s |")
    if todo:
        raise SystemExit(f"{len(todo)} trials of this round left")


if __name__ == "__main__":
    main()
