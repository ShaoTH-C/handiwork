"""Tables and figures of the trials."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import _core
from .bench import USUAL
from .sim import tuned
from .trial import LIMIT, PERIOD

SEARCHES = ("belief", "spiral", "lissajous")
# what is turned up one by one: what the axis says, and the factor to its unit
SWEEPS = {
    "noise": ("sensor noise, times", 1),
    "friction": ("friction", 1),
    "misfit": ("peg taken for thicker, mm", 1e3),
    "tilt": ("face direction wrong by, ± deg", 180 / math.pi),
    "period": ("period, ms", 1e3),
    "delay": ("delay, periods", 1),
}
FIGURES = {"sweeps": ("noise", "friction", "misfit", "tilt"), "rate": ("period", "delay")}

# skill, source, world, part, clearance per side, position error, tilt, sensing, counts as success, success, and in mm the clearance
# and how far off the position is that the policy or the skill is told
PUBLISHED = [
    ("insert", "2610.23849", "MuJoCo, 2 x 8192 trials", "stadium peg, 38-91 x 20-54 mm", "1.0-1.5", "+-12.5 per axis",
     "fixture +-5, in hand +-10 deg", "joint state", "bottom face seated", "99.4 % in 0.8 s from the first contact (97.2 % with vision)", (1.0, 12.5)),
    ("insert", "2610.23849", "real, 237 trials", "8 pegs", "1.11-1.49, one 0.5", "+-25 per axis",
     "fixture +-10, in hand +-20 deg", "joint state", "judged by the operator", "73 % (173/237)", (1.0, 25.0)),
    ("insert", "2404.03943", "Drake, 600 trials", "20 mm peg, no chamfer", "1", "6.7-15",
     "none", "joint state and torque", "fully inserted", "99.3 % in 10.2 s; spiral at 5 N 84.8 % in 102.9 s", (1.0, 12.5)),
    ("insert", "FORGE", "real, 45 trials", "8 mm round peg", "0.25", "estimate off by up to 5",
     "none", "force from joint torques", "within 1 mm of the base", "84 % in 2.8 s", (0.25, 5.0)),
    ("insert", "IndustReal", "Isaac Gym, 5 x 1000 trials", "8, 12, 16 mm pegs, round and rectangular", "0.25-0.3", "+-10, observed +-1",
     "yaw +-5 deg", "joint state and part poses", "less than 3 mm from the seat", "88.6 %", (0.25, 1.0)),
    ("insert", "IndustReal", "real, 60 trials", "same pegs", "0.25-0.3", "+-10, observed +-2",
     "yaw +-5 deg", "joint state and part poses", "full insertion", "76.7 %", (0.25, 2.0)),
    ("insert", "AutoMate", "Isaac Gym, 5000 trials each", "100 assemblies", "0.5", "+-10, observed +-2",
     "+-5 deg", "joint state and part poses", "not stated", "81.5 %, a policy for each", (0.5, 2.0)),
    ("insert", "AutoMate", "Isaac Gym", "20 of them", "0.5", "+-10, observed +-2",
     "+-5 deg", "joint state and part poses", "not stated", "80.4 %, one policy for all", (0.5, 2.0)),
    ("insert", "AutoMate", "real, 200 trials", "20 assemblies", "0.25-0.5", "+-10, observed +-2",
     "yaw +-5 deg", "joint state and part poses", "not stated", "86.5 % specialists, 84.5 % one policy", (0.25, 2.0)),
    ("mesh", "2610.23849", "MuJoCo, 8192 trials", "spur gears m 2-3.5, z 12-28", "bore 0.75-1.0, backlash 0.4-0.6", "+-7.5 per axis",
     "fixture +-5, in hand +-5 deg", "joint state", "within 1 mm of the collar and meshed", "more than 99.9 %", (0.75, 7.5)),
    ("mesh", "2610.23849", "MuJoCo", "the same", "bore 0.5-1.0, backlash 0.2-0.6", "starts 12 off in the median",
     "fixture up to 10 deg", "joint state", "the same", "98 %", (0.75, 12.0)),
    ("mesh", "FORGE", "real, 45 trials", "medium gear", "0.25", "estimate off by up to 5",
     "none", "force from joint torques", "within 1 mm of the base", "98 %", (0.25, 5.0)),
    ("mesh", "IndustReal", "Isaac Gym, 5 x 1000 trials", "gears", "0.25", "+-10, observed +-1",
     "yaw +-15 deg", "joint state and part poses", "less than 3 mm from the seat", "82.0 %", (0.25, 1.0)),
    ("mesh", "IndustReal", "real, 40 trials", "gears", "0.25", "+-10, observed +-2",
     "yaw +-5 deg", "joint state and part poses", "full insertion", "92.5 %", (0.25, 2.0)),
    ("thread", "2610.23849", "MuJoCo, 8192 trials", "nuts M24-M42", "flank 0.1-0.2", "+-0.42 bolt diameters",
     "fixture +-5, in hand +-10 deg", "joint state", "a quarter turn after the catch, within 1 mm of the axis", "more than 99.7 %",
     (0.15, 10.0)),
    ("thread", "2610.23849", "MuJoCo", "the same", "flank 0.05-0.2", "starts 19 off in the median",
     "fixture up to 10 deg", "joint state", "the same", "93 %", (0.15, 19.0)),
    ("thread", "FORGE", "real, 45 trials", "M16 nut", "not stated", "estimate off by up to 5",
     "none", "force from joint torques", "a quarter thread down", "69 %", (0.15, 5.0)),
    ("thread", "Factory", "Isaac Gym, 1024 trials", "M16 nut", "0.74-1.07", "+-3, height 0-3",
     "not stated", "part poses and velocities", "less than one thread from the base", "85.6 % (74.2 % with pick and place)", (0.15, 2.5)),
]  # fmt: skip

SURFACE = {"light": "#ffffff", "dark": "#0d1117"}
INK = {"light": "#191919", "dark": "#efefef"}
SERIES = {"light": ("#e8400c", "#2a6fc4", "#7a7a7a"), "dark": ("#f26025", "#4f94e8", "#9c9c9c")}
RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")


def wilson(k, n, z=1.96):
    p, q = k / n, z * z / n
    half = z * math.sqrt(p * (1 - p) / n + q / (4 * n))
    low, high = (p + q / 2 - half) / (1 + q), (p + q / 2 + half) / (1 + q)
    # rounding puts them on the wrong side of 0 and 1
    return min(p, low), max(p, high)


def said(tuning):
    """A tuning as text, whether 3 degrees were written with nine digits or with all of them."""
    return json.dumps(tuning and {k: round(v, 6) for k, v in tuning.items()}, sort_keys=True)


class Key(NamedTuple):
    skill: str
    robot: str
    search: str
    clearance: float | None
    error: float
    noise: float
    friction: float
    misfit: float
    tilt: float
    period: float
    delay: int
    limit: float
    tuning: str

    @classmethod
    def of(cls, row):
        r = USUAL | {"period": PERIOD[row.get("robot", "panda")]} | row
        return cls(
            r["skill"], r["robot"], r["search"], r["clearance"], r["camera_error"], *(r[k] for k in SWEEPS), r["limit"], said(r["tuning"])
        )

    def odd(self):
        """The conditions that are not the usual ones."""
        plain = USUAL | {"period": PERIOD[self.robot]}
        odd = {k: f"{k} {unit * getattr(self, k):g}" for k, (_, unit) in SWEEPS.items() if getattr(self, k) != plain[k]}
        # a job of one's own can hold any skill
        skills = [self.skill] if self.skill in _core.BLIND else [*_core.BLIND, ""]
        if self.tuning not in [said(tuned(k, self.search)) for k in skills]:
            odd["tuning"] = f"{self.search} {self.tuning}"
        if self.limit != LIMIT:
            odd["limit"] = f"a limit of {self.limit:g} s"
        return odd

    def usual(self, but=""):
        return not self.odd().keys() - {but}

    def order(self):
        return (list(PERIOD).index(self.robot), SEARCHES.index(self.search), -(self.clearance or 0), self.error, *self[5:])


def middle(x):
    return float(np.median(x)) if len(x) else math.inf


def quarters(x):
    """First quarter, median and third quarter of numbers of which some can be infinite."""
    first, third = np.percentile(x, (25, 75), method="lower")
    return first, middle(x), third


class Cell:
    def __init__(self, rows):
        good = [r for r in rows if r["ok"]]
        self.n, self.good = len(rows), len(good)
        self.low, self.high = wilson(self.good, self.n)
        self.claimed = sum(r["claimed"] for r in rows)
        self.false = sum(r["claimed"] and not r["ok"] for r in rows)
        self.missed = sum(r["ok"] and not r["claimed"] for r in rows)
        self.peak, self.rolls = (np.array([r.get(k, 0) for r in good]) for k in ("peak_force", "rolls"))
        done = [r for r in good if r["claimed"]]
        self.arrivals = np.sort([r["time"] for r in done])
        # whatever did not get there took longer than all the others
        never = [math.inf] * (self.n - len(done))
        self.time, self.path = (np.array([r[k] for r in done] + never) for k in ("time", "path"))
        self.reasons = Counter(r["reason"] or "claimed" for r in rows if not r["ok"])

    def rate(self):
        return f"{100 * self.good / self.n:.1f} % ({self.good}/{self.n}, {100 * self.low:.1f}-{100 * self.high:.1f})"

    def row(self):
        medians = {
            k: round(m, 6) if (m := middle(x)) < math.inf else None
            for k, x in (("time", self.time), ("path", self.path), ("peak_force", self.peak), ("rolls", self.rolls))
        }
        counts = {"n": self.n, "ok": self.good, "claimed": self.claimed, "false_claims": self.false}
        curve = [round(float(t), 2) for t in self.arrivals]
        return counts | {"low": round(self.low, 4), "high": round(self.high, 4)} | medians | {"curve": curve}


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def short(x, digits):
    return f"{x:.{digits}f}" if x < math.inf else "-"


def numbers(x):
    """What every table says about a cell."""
    interval = f"{100 * x.low:.1f}-{100 * x.high:.1f}"
    good, false = f"{100 * x.good / x.n:.1f}", f"{100 * x.false / x.n:.1f}"
    hard = np.percentile(x.peak, 95) if x.good else math.inf
    middles = short(middle(x.time), 1), short(1e3 * middle(x.path), 1), short(middle(x.peak), 0)
    return x.n, good, interval, false, *middles, short(hard, 0)


NUMBERS = ("trials", "success %", "95 % interval", "false success %", "time s", "path mm", "peak force N", "95th percentile N")


def results(cells):
    usual = {k: x for k, x in sorted(cells.items(), key=lambda kv: kv[0].order()) if k.usual()}
    for skill in dict.fromkeys(k.skill for k in usual):
        mine = {k: x for k, x in usual.items() if k.skill == skill}
        others = any(k.robot != "panda" for k in mine)
        rows, bad = [], []
        for k, x in mine.items():
            name = (k.robot,) * others + (k.search, f"{(k.clearance or 0) * 1e3:g}", f"+-{k.error * 1e3:g}")
            rows.append((*name, *numbers(x)))
            if x.reasons or x.missed:
                why = ", ".join(f"{r} {n}" for r, n in x.reasons.most_common()) or "-"
                bad.append((*name, x.n - x.good, why, x.missed))
        print(f"## {skill}\n")
        head = ("robot",) * others + ("search", "clearance mm", "camera error mm")
        table((*head, *NUMBERS), rows)
        if bad:
            table((*head, "failed", "reasons", "succeeded without claiming it"), bad)
    print("Clearance per side, camera error uniform per axis. Time from the first hover over the feature and path of the tip on the")
    print("surface are medians of all trials, where one that did not get there took longer than any other. Peak force is the largest")
    print("that the skill felt behind its 40 Hz filter, of those that did. Success is judged on the true poses, a false success is a")
    print("trial the skill called done and the true poses do not confirm.\n")


def swept(cells, what):
    """Cells that differ in one condition: what they share, and then its values with their cells."""
    lines, turned = defaultdict(dict), set()
    for k, x in sorted(cells.items(), key=lambda kv: kv[0].order()):
        if k.usual(but=what):
            lines[k[:5]][getattr(k, what)] = x
        if [*k.odd()] == [what]:
            turned.add(k[:5])
    return {k: sorted(v.items()) for k, v in lines.items() if k in turned}


def sweeps(cells):
    for what, (label, unit) in SWEEPS.items():
        rows = []
        for k, line in swept(cells, what).items():
            shared = *k[:3], f"{(k[3] or 0) * 1e3:g}", f"+-{k[4] * 1e3:g}"
            rows += [(*shared, f"{unit * v:g}", *numbers(x)) for v, x in line]
        if rows:
            print(f"## Against {label}\n")
            table(("skill", "robot", "search", "clearance mm", "camera error mm", label, *NUMBERS), rows)


def left_out(cells, faults):
    odd = Counter({f"broke off, {note}": n for note, n in faults.items()})
    for k, x in cells.items():
        why = k.odd()
        if len(why) > 1 or why.keys() & {"tuning", "limit"}:
            odd[f"with {', '.join(why.values())}"] += x.n
    if odd:
        print(f"{odd.total()} trials are in no table: {'; '.join(f'{n} {why}' for why, n in odd.most_common())}\n")


def nearest(cells, skill, at):
    keys = [k for k in cells if k[:3] == (skill, "panda", "belief") and k.usual() and k.clearance and k.error]
    if not keys:
        return "-"
    k = min(keys, key=lambda k: abs(math.log(k.clearance * 1e3 / at[0])) + abs(math.log(k.error * 1e3 / at[1])))
    return f"{cells[k].rate()} at {k.clearance * 1e3:g}, +-{k.error * 1e3:g}, {short(middle(cells[k].time), 1)} s"


def comparison(cells):
    print("## Published numbers\n")
    head = ("skill", "source", "world", "part", "clearance per side mm", "position error mm", "tilt", "sensing", "counts as success")
    parts = {"insert": "16 mm round peg, no chamfer", "mesh": "gear m 2, z 20 next to z 20", "thread": "nut M24x3"}
    done = {
        "insert": "tip within 1 mm of the seat",
        "mesh": "within 1 mm of the seat, teeth in gaps",
        "thread": "a quarter turn past the catch",
    }
    rows = [
        (s, "ours", "MuJoCo", parts[s], "last column", "last column", "none", "wrist force/torque, joints", done[s], "", "") for s in parts
    ]
    rows += [(*p[:-1], nearest(cells, p[0], p[-1])) for p in PUBLISHED]
    table((*head, "success", "ours, nearest cell"), rows)


def style(mode):
    import matplotlib as mpl

    mpl.use("Agg")
    ink, surface = INK[mode], SURFACE[mode]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
        "axes.linewidth": 1.1, "axes.edgecolor": ink, "axes.labelcolor": ink, "axes.facecolor": surface, "axes.titlesize": 11,
        "axes.labelsize": 12, "text.color": ink, "xtick.color": ink, "ytick.color": ink, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 6.5,
        "figure.facecolor": surface, "savefig.facecolor": surface, "svg.fonttype": "path", "svg.hashsalt": "handiwork",
    })  # fmt: skip
    import matplotlib.pyplot as plt

    return plt


def grid(cells):
    mine = {k[2:5]: v for k, v in cells.items() if k[:2] == ("insert", "panda") and k.usual()}
    searches = [s for s in SEARCHES[:2] if any(k[0] == s for k in mine)]
    return mine, searches, sorted({k[1] for k in mine}, reverse=True), sorted({k[2] for k in mine})


def figure_success(plt, cells, mode, path):
    from matplotlib.colors import LinearSegmentedColormap

    mine, searches, clear, errors = grid(cells)
    ramp = LinearSegmentedColormap.from_list("s", RAMP if mode == "light" else RAMP[::-1])
    fig, axes = plt.subplots(1, len(searches), figsize=(4.1 * len(searches), 3.5), sharey=True, squeeze=False, layout="constrained")
    for ax, s in zip(axes[0], searches):
        for i, c in enumerate(clear):
            for j, e in enumerate(errors):
                if (s, c, e) not in mine:
                    continue
                x = mine[s, c, e]
                p = x.good / x.n
                face = ramp(p)
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, facecolor=face, linewidth=0))
                bright = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]
                ax.text(j, i, f"{100 * p:.0f}", ha="center", va="center", color="#191919" if bright > 0.55 else "#ffffff")
        ax.set(xlim=(-0.5, len(errors) - 0.5), ylim=(len(clear) - 0.5, -0.5), title=s)
        ax.set_xticks(range(len(errors)), [f"{e * 1e3:g}" for e in errors])
        ax.set_yticks(range(len(clear)), [f"{c * 1e3:g}" for c in clear])
        ax.tick_params(length=0)
        ax.set_xlabel("camera error, ± mm per axis")
    axes[0][0].set_ylabel("clearance per side, mm")
    fig.suptitle("peg insertion, success in %", fontsize=12)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def figure_path(plt, cells, mode, path):
    from matplotlib.ticker import LogLocator, NullFormatter

    mine, searches, clear, errors = grid(cells)
    paths = {k: quarters(1e3 * x.path) for k, x in mine.items()}
    top = 1.5 * max((v for q in paths.values() for v in q if v < math.inf), default=1.0)
    fig, axes = plt.subplots(1, len(errors), figsize=(1.0 + 1.75 * len(errors), 3.3), sharey=True, squeeze=False, layout="constrained")
    for ax, e in zip(axes[0], errors):
        for i, s in enumerate(searches):
            xs = [j for j, c in enumerate(clear) if (s, c, e) in mine]
            if not xs:
                continue
            low, half, high = np.array([paths[s, clear[j], e] for j in xs]).T
            colour = SERIES[mode][i]
            ax.fill_between(xs, np.minimum(low, top), np.minimum(high, top), color=colour, alpha=0.14, linewidth=0)
            half[half == math.inf] = math.nan
            ax.plot(xs, half, color=colour, marker="so"[i], label=s, markeredgecolor=SURFACE[mode], markeredgewidth=0.8)
        ax.set_yscale("log")
        ax.set_ylim(top=top)
        ax.set_title(f"±{e * 1e3:g} mm")
        ax.set_xticks(range(len(clear)), [f"{c * 1e3:g}" for c in clear])
        ax.set_xlim(-0.4, len(clear) - 0.6)
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="both", top=True, right=True)
    axes[0][0].set_ylabel("path of the tip, mm")
    fig.suptitle("peg insertion, path of the search by camera error", fontsize=12)
    fig.supxlabel("clearance per side, mm", fontsize=12)
    axes[0][0].legend(loc="upper left", handlelength=1.8)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def head(fig, title, lines):
    """Title on the left and legend on the right, in one row above the axes."""
    fig.legend([*lines.values()], [*lines], loc="outside upper right", ncols=len(lines), handlelength=1.8)
    fig.text(0.015, 1 - 0.2 / fig.get_figheight(), title, fontsize=12, va="center")


def figure_time(plt, cells, mode, path):
    """Share of the pegs that are in, over the time since the first hover. What fails stays below the top for ever."""
    mine = {k[2:5]: v for k, v in cells.items() if k[:2] == ("insert", "panda") and k.usual()}
    clear = sorted({k[1] for k in mine}, reverse=True)
    errors = [e for e in (5e-3, 1.25e-2) if any(k[2] == e for k in mine)] or sorted({k[2] for k in mine})[-1:]
    size = max(7.0, 1.0 + 1.9 * len(clear)), 1.0 + 1.75 * len(errors)
    fig, axes = plt.subplots(len(errors), len(clear), figsize=size, sharex=True, sharey=True, squeeze=False, layout="constrained")
    drawn = {}
    for i, e in enumerate(errors):
        for j, c in enumerate(clear):
            ax = axes[i][j]
            lines = [(n, s, mine[s, c, e]) for n, s in enumerate(SEARCHES) if (s, c, e) in mine]
            for n, s, x in lines:
                t, share = [0.5, *x.arrivals, LIMIT], 100 / x.n * np.arange(len(x.arrivals) + 1)
                [drawn[s]] = ax.step(t, [*share, share[-1]], where="post", color=SERIES[mode][n], zorder=3 - n)
            if i == 0:
                ax.set_title(f"{c * 1e3:g} mm")
            ax.grid(axis="y", color=INK[mode], alpha=0.12, linewidth=0.8)
        axes[i][0].set_ylabel(f"±{e * 1e3:g} mm", fontsize=11)
    ax.set(xscale="log", xlim=(0.5, LIMIT), ylim=(0, 104), yticks=(0, 50, 100))
    ax.set_xticks((1, 3, 10, 30), ("1", "3", "10", "30"))
    ax.minorticks_off()
    head(fig, "pegs that are in, %, by clearance per side and camera error", {s: drawn[s] for s in SEARCHES if s in drawn})
    fig.supxlabel("time since the first hover, s", fontsize=12)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def panels_of(cells, name):
    """Lines of success over what the figure `name` turns up, all with the clearance and the camera error that most of them have."""
    peg = {k: x for k, x in cells.items() if k.skill == "insert"}
    panels = {what: swept(peg, what) for what in FIGURES[name]}
    count = Counter(k[3:5] for lines in panels.values() for k, line in lines.items() for _ in line)
    if not count:
        return {}, None
    [(at, _)] = count.most_common(1)
    panels = {what: {k: line for k, line in lines.items() if k[3:5] == at} for what, lines in panels.items()}
    return {what: lines for what, lines in panels.items() if lines}, at


def figure_sweeps(plt, cells, mode, path):
    """Success above, and below it the time, as a band from the first to the third quarter of all trials."""
    from matplotlib.transforms import ScaledTranslation

    panels, (clearance, error) = panels_of(cells, path.stem.split("-")[0])
    names = list(dict.fromkeys(k[1:3] for lines in panels.values() for k in lines))
    alone = len({robot for robot, _ in names}) == 1
    size = 0.8 + 2.5 * len(panels), 5.4
    fig, axes = plt.subplots(2, len(panels), figsize=size, sharex="col", sharey="row", squeeze=False, layout="constrained")
    usual = USUAL | {"period": PERIOD[names[0][0]]}
    for (ax, low), (what, lines) in zip(axes.T, panels.items()):
        label, unit = SWEEPS[what]
        for a in (ax, low):
            a.axvline(unit * usual[what], color=INK[mode], alpha=0.55, lw=1, ls=(0, (2, 3)), label="usual", zorder=0)
        for k, line in lines.items():
            i = SEARCHES.index(k[2]) if alone else names.index(k[1:3])
            xs, y = [unit * v for v, _ in line], [100 * x.good / x.n for _, x in line]
            bars = [[p - 100 * x.low for p, (_, x) in zip(y, line)], [100 * x.high - p for p, (_, x) in zip(y, line)]]
            look = {"color": SERIES[mode][i % 3], "marker": "so^d"[i % 4], "markeredgecolor": SURFACE[mode], "markeredgewidth": 0.8}
            aside = ScaledTranslation((names.index(k[1:3]) - (len(names) - 1) / 2) / 24, 0, fig.dpi_scale_trans)
            name = k[2] if alone else " ".join(k[1:3])
            ax.errorbar(xs, y, bars, label=name, transform=ax.transData + aside, capsize=2.5, elinewidth=1, **look)
            first, half, third = np.array([quarters(x.time) for _, x in line]).T
            low.fill_between(xs, np.minimum(first, LIMIT), np.minimum(third, LIMIT), color=look["color"], alpha=0.14, linewidth=0)
            half[half == math.inf] = math.nan
            low.plot(xs, half, **look)
        xs = [unit * v for line in lines.values() for v, _ in line]
        room = 0.07 * (max(xs) - min(xs))
        low.set(xlabel=label, xlim=(min(xs) - room, max(xs) + room))
        if what == "noise":
            low.set_xscale("log", base=2)
            low.set_xticks([1, 4, 16, 64], ["0.05", "0.2", "0.8", "3.2"])
            low.set(xlabel="sensor noise, N per sample", xlim=(0.6 * min(xs), 1.7 * max(xs)))
    axes[0][0].set(ylabel="success, %", ylim=(-3, 103))
    axes[1][0].set(ylabel="time, s", yscale="log", ylim=(2, LIMIT))
    axes[1][0].set_yticks([3, 10, 30, 90], ["3", "10", "30", "90"])
    for ax in axes.flat:
        ax.minorticks_off()
    (dotted, *lines), (_, *words) = axes[0][0].get_legend_handles_labels()
    title = f"peg insertion, {1e3 * clearance:g} mm per side, camera ±{1e3 * error:g} mm"
    head(fig, title, dict(zip(words, lines)) | {"usual": dotted})
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def report(where="bench/out", figures=None):
    """Print the tables of WHERE/*.jsonl and write WHERE/summary.json, with `figures` also the drawings into that directory."""
    groups, faults = defaultdict(dict), Counter()
    for f in sorted(Path(where).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["reason"] == "fault":
                faults[r["note"]] += 1
            else:
                groups[Key.of(r)][r["seed"]] = r
    if not groups:
        raise ValueError(f"no trials in {where}" + "".join(f", {n} broke off: {note}" for note, n in faults.most_common(1)))
    cells = {k: Cell(list(v.values())) for k, v in groups.items()}
    results(cells)
    sweeps(cells)
    left_out(cells, faults)
    comparison(cells)
    summary = [k._asdict() | {"tuning": json.loads(k.tuning)} | x.row() for k, x in cells.items()]
    Path(where, "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    drawings = {}
    if any(k[:2] == ("insert", "panda") and k.usual() for k in cells):
        drawings |= {"success": figure_success, "time": figure_time, "path": figure_path}
    drawings |= {name: figure_sweeps for name in FIGURES if panels_of(cells, name)[0]}
    if figures and drawings:
        figures = Path(figures)
        figures.mkdir(parents=True, exist_ok=True)
        for mode in SURFACE:
            plt = style(mode)
            for name, draw in drawings.items():
                draw(plt, cells, mode, figures / f"{name}-{mode}.svg")
        print(f"figures in {figures}")
