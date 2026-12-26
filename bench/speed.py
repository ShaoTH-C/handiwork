"""What one step costs, by replaying the measurements of a run without the physics: python bench/speed.py"""

import time
from pathlib import Path

import numpy as np

import handiwork as hw

REPEATS = 9
OUT = Path("bench/out/speed.md")


def cell(b):
    """ms per control tick of the whole cell, the smallest of all repeats."""
    senses = b.rows[: b.n, :22].tolist()
    frames = dict(b.frames)
    best = np.full(b.n, np.inf)
    for _ in range(REPEATS):
        e = hw.Engine(hw.ARM_JSON, b.manifest_json, b.job_json, b.seed)
        for i, s in enumerate(senses):
            if i in frames:
                e.observe(frames[i])
            t = time.perf_counter()
            e.tick(s)
            best[i] = min(best[i], time.perf_counter() - t)
    return 1e3 * best


class Listener:
    """A robot that keeps what it said."""

    def __init__(self, robot):
        self.robot, self.period, self.wrist, self.states = robot, robot.period, robot.wrist, []

    def read(self):
        self.states.append(self.robot.read())
        return self.states[-1]

    def write(self, command):
        self.robot.write(command)


def one(period):
    """ms per `hw.Insert.tick`."""
    robot = Listener(hw.FloatingHand("insert", clearance=1e-4, period=period))
    task = hw.Peg(8e-3), hw.Hole(8.1e-3, 0.025), [0.483, -0.004, 0.038]
    done = hw.insert(robot, *task, tip=robot.robot.tip)
    assert done.ok, done.reason
    best = np.full(len(robot.states), np.inf)
    for _ in range(REPEATS):
        step = hw.Insert(*task, tip=robot.robot.tip, period=period)
        for i, s in enumerate(robot.states):
            if step.done:
                break
            t = time.perf_counter()
            step.tick(s)
            best[i] = min(best[i], time.perf_counter() - t)
    return 1e3 * best[np.isfinite(best)]


def physics(name):
    best = np.inf
    for _ in range(3):
        b = hw.Bench(name)
        t = time.perf_counter()
        for _ in range(3000):
            b.tick()
        best = min(best, (time.perf_counter() - t) / 3)
    return 1 / best


def main():
    rows = []
    for period in (1e-3, 2e-3, 8e-3):
        ms = one(period)
        rows.append((f"`hw.Insert.tick`, period {1e3 * period:g} ms", np.median(ms), np.percentile(ms, 99)))
    for error in (0.005, 0.0125):
        b = hw.Bench("insert", camera_error=error, log=True)
        hw.run(b)
        ms, tel = cell(b), b.rows[: b.n, 32:]
        feeling = (tel[:, 1] == 3) & (tel[:, 2] == 3)
        plan = ms > 2
        name = f"cell, +-{1e3 * error:g} mm"
        rows += [
            (f"{name}: control tick", np.median(ms[~plan]), np.percentile(ms[~plan], 99)),
            (f"{name}: control tick while feeling", np.median(ms[feeling]), np.percentile(ms[feeling], 99)),
            (f"{name}: planning a move", np.median(ms[plan]) if plan.any() else 0, ms[plan].max() if plan.any() else 0),
        ]
    text = "| | median ms | 99th percentile, longest for a plan |\n|---|---|---|\n"
    text += "".join(f"| {name} | {a:.3f} | {b:.3f} |\n" for name, a, b in rows)
    text += f"\nThe cell with physics, engine and Python runs {physics('insert'):.1f} times faster than real time on one core.\n"
    print(text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
