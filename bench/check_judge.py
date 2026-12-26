"""Is what the judge calls done really done? After a run the peg is pushed, the nut pulled, the gear next to the meshed one turned."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import handiwork as hw

HOLD = np.array([600, 600, 600, 600, 250, 150, 50.0])
SIDE, DOWN, PULL = 10.0, 20.0, 50.0  # N
TURN = math.radians(60)


class Shaken:
    """The scene after a run, with the arm held where it is."""

    def __init__(self, bench):
        self.b, self.m, self.d = bench, bench.m, bench.d
        self.rest = self.d.qpos[:7].copy()
        goal = bench.goals[0]
        self.part = self.m.body(f"part_{goal['part']}").id
        self.feature = bench.feature()

    def go(self, seconds, act=lambda: None):
        m, d = self.m, self.d
        for _ in range(round(seconds / m.opt.timestep)):
            d.ctrl[:7] = HOLD * (self.rest - d.qpos[:7]) - 0.1 * HOLD * d.qvel[:7] + d.qfrc_bias[:7]
            act()
            mujoco.mj_step(m, d)
        d.xfrc_applied[:] = 0
        d.qfrc_applied[:] = 0

    def pull(self, force, seconds=0.4):
        self.d.xfrc_applied[self.part, :3] = force
        self.go(seconds)

    def tip(self):
        """End of the part seen from its mate, and its yaw."""
        d, board = self.d, self.m.body("board").id
        R = d.xmat[board].reshape(3, 3)
        x = R.T @ (d.xpos[self.part] - d.xpos[board]) - self.feature["frame"][:3]
        A = R.T @ d.xmat[self.part].reshape(3, 3)
        return x, math.atan2(A[1, 0], A[0, 0]), math.degrees(math.acos(min(1.0, A[2, 2])))


def peg(s, clearance):
    """Stays in its hole and does not sink any further."""
    x, _, _ = s.tip()
    worst = 0.0
    for f in ([SIDE, 0, 0], [-SIDE, 0, 0], [0, SIDE, 0], [0, -SIDE, 0], [0, 0, -DOWN]):
        s.pull(f)
        y = s.tip()[0]
        worst = max(worst, abs(y[2] - x[2]), math.hypot(*y[:2]) - clearance)
    return worst < 1e-3 and y[2] < -0.8 * s.feature["depth"], {"moved_mm": 1e3 * worst, "depth_mm": -1e3 * y[2]}


def gear(s, _):
    """Turns with the gear next to it."""
    m, d = s.m, s.d
    other = s.feature["neighbours"][0]
    j = m.body(other["body"]).jntadr[0]
    q, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    teeth = next(p["teeth"] for p in s.b.manifest["parts"] if p["name"] == s.b.goals[0]["part"])
    off, turned = 0.0, 0.0
    for way in (1, -1):
        s.go(0.1)
        a, before, total = d.qpos[q], s.tip()[1], 0.0

        def drive(way=way):
            d.qfrc_applied[v] = np.clip(0.2 * (3.0 * way - d.qvel[v]), -0.5, 0.5)

        for _ in range(20):
            s.go(TURN / 3.0 / 20, drive)
            now = s.tip()[1]
            total += math.remainder(now - before, 2 * math.pi)
            before = now
        off = max(off, abs(total * teeth + (d.qpos[q] - a) * other["teeth"]) / (2 * math.pi))
        turned = max(turned, abs(d.qpos[q] - a))
    z = s.tip()[0][2]
    return turned > 0.8 * TURN and off < 0.3 and -z > s.feature["seat_depth"] - 1.5e-3, {
        "turned_deg": math.degrees(turned),
        "off_teeth": off,
    }


def nut(s, _):
    """Does not come off."""
    x, _, _ = s.tip()
    s.pull([0, 0, PULL], 0.6)
    y, _, tilt = s.tip()
    return y[2] - x[2] < 1e-3 and tilt < 2, {"lifted_mm": 1e3 * (y[2] - x[2]), "tilt_deg": tilt}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("job", nargs="*", help="insert, mesh, thread")
    a.add_argument("--first", type=int, default=1001)
    a.add_argument("--trials", type=int, default=20)
    a.add_argument("--error", type=float, default=5.0, help="camera error, mm")
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    for job in a.job or ["insert", "mesh", "thread"]:
        test = {"insert": peg, "mesh": gear, "thread": nut}[job]
        rows = []
        for seed in range(a.first, a.first + a.trials):
            b = hw.Bench(job, seed, scatter=True, camera_error=1e-3 * a.error)
            r = hw.run(b, limit=90)
            holds, how = test(Shaken(b), r.clearance) if r.reason != "sim_unstable" else (False, {})
            rows.append(
                {"job": job, "seed": seed, "claimed": r.claimed, "judged": r.ok, "holds": bool(holds)}
                | {k: round(float(v), 3) for k, v in how.items()}
            )
            if a.out:
                with a.out.open("a") as f:
                    f.write(json.dumps(rows[-1]) + "\n")
            if len({r.claimed, r.ok, rows[-1]["holds"]}) > 1:
                print(rows[-1])
        n = [sum(r[k] for r in rows) for k in ("claimed", "judged", "holds")]
        both = sum(r["judged"] == r["holds"] for r in rows)
        print(f"{job}: {len(rows)} runs, {n[0]} claimed, {n[1]} judged done, {n[2]} hold; judge and physics agree in {both}")


if __name__ == "__main__":
    main()
