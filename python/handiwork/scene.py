"""Boards with holes, shafts and bolts, the parts that go on them, and the jobs made of both."""

import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import _core

KEYS = {"scene", "goals", "options", "disturb"}
OPTIONS = {"search", "camera_error"}
GOAL = {"pred", "part", "feature"}
CLEARANCE = ("clearance", "bore_clearance", "flank_clearance")


class Scene(NamedTuple):
    """What `build` makes: MJCF, and a manifest with frames, clearances and masses."""

    xml: str
    manifest: dict


def dumps(x):
    return json.dumps(x, default=lambda a: a.tolist())


def build(spec: dict, arm: bool = False) -> Scene:
    """A board with holes, shafts and bolts and the parts for them, as exact convex pieces for MuJoCo.

    The spec is a dict in SI units, clearances are per side, poses are x y z and a quaternion with w first:

        fixtures   name, at (x y on the board), kind and
          hole     radius (of its peg), clearance, depth, chamfer 0, block 0.07
          shaft    radius, height, neighbours (names of gears that turn next to it)
          bolt     d, pitch, length
        parts      name, pose, kind and
          peg      radius, length
          gear     module, teeth, width, bore_clearance, backlash
          nut      d, pitch, flank_clearance, height
        board      pose, size
        friction   of parts and board, 0.3
        goals      a list of pred (inserted, meshed, threaded), part, feature;
                   without it every part goes to the first fixture it fits

    With `arm` the Panda stands in front of the board, else the table is bare. A gripper of your own touches the parts with
    MuJoCo's default contype, and `manifest["parts"][i]["grasp"]` lists where it can hold them: `pose` of the tool as seen
    from the part, and `opening`.
    """
    check_goals(spec)
    xml, manifest = _core.build(dumps(spec), *[_core.PANDA_XML] * arm)
    return Scene(xml, json.loads(manifest))


def check_goals(job):
    for g in job.get("goals") or ():
        if wrong := g.keys() - GOAL:
            raise ValueError(f"goal: unknown key {', '.join(map(repr, sorted(wrong)))}, expected {', '.join(sorted(GOAL))}")


def load(job):
    """A job by its name, from a file, or the dict itself."""
    if not isinstance(job, dict):
        if job in _core.JOBS:
            job = json.loads(_core.JOBS[job])
        elif Path(job).suffix == ".json":
            job = json.loads(Path(job).read_text(encoding="utf-8"))
        else:
            raise ValueError(f"no job {job!r}: it is one of {', '.join(_core.JOBS)}, a .json file or a dict")
    if "scene" not in job:
        raise ValueError("a job needs a `scene`")
    for wrong, right in ((job.keys() - KEYS, KEYS), (job.get("options", {}).keys() - OPTIONS, OPTIONS)):
        if wrong:
            raise ValueError(f"job: unknown key {', '.join(map(repr, sorted(wrong)))}, expected {', '.join(sorted(right))}")
    check_goals(job)
    return job


def scene_of(job, clearance=None, friction=None):
    """The scene of a job with its goals, or the scene itself."""
    job = {"scene": job} if isinstance(job, dict) and "scene" not in job else load(job)
    scene = {"fixtures": [], "parts": []} | job["scene"] | {k: job[k] for k in ("goals",) if k in job}
    if friction is not None:
        scene["friction"] = friction
    return scene if clearance is None else with_clearance(scene, clearance)


def scattered(scene, seed):
    """Board within 15 mm and 5 degrees, parts within 15 mm and turned by any yaw."""
    rng = np.random.default_rng(seed)

    def moved(p, yaw):
        a = rng.uniform(-yaw, yaw) / 2
        at = [p[0] + rng.uniform(-0.015, 0.015), p[1] + rng.uniform(-0.015, 0.015), p[2]]
        c, s, (w, x, y, z) = math.cos(a), math.sin(a), p[3:]
        return [*at, c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]

    board = {"pose": [0.52, 0, 0, 1, 0, 0, 0]} | scene.get("board", {})
    board["pose"] = moved(board["pose"], math.radians(5))
    return {**scene, "board": board, "parts": [{**p, "pose": moved(p["pose"], math.pi)} for p in scene["parts"]]}


def with_clearance(scene, c):
    def changed(xs):
        return [{**x, **{k: c for k in CLEARANCE if k in x}} for x in xs]

    return {**scene, "fixtures": changed(scene["fixtures"]), "parts": changed(scene["parts"])}


def clearance_of(scene, goal):
    mates = [x for x in scene["fixtures"] + scene["parts"] if x["name"] in (goal.get("feature"), goal.get("part"))]
    return next((x[k] for x in mates for k in CLEARANCE if k in x), None)
