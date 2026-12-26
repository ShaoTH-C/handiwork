"""The cell in MuJoCo: physics, camera and engine in one loop of 1 ms."""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import _core
from .scene import dumps, load, scattered, scene_of
from .stage import Stage

SEARCH = {"belief": 0, "spiral": 1, "lissajous": 2}
SKILL = {"inserted": "insert", "meshed": "mesh", "threaded": "thread", "at": "place"}
STATES = ("free", "surface", "edge", "in", "two-point", "jammed", "seated")
PULL = 300.0  # N/m per kg of the pulled body, critically damped
SENSE, CMD = 22, 32
TEL = 128


def turned(q, v, back=False):
    """Rows of v turned by the quaternions in q, or back."""
    u = -q[:, 1:] if back else q[:, 1:]
    c = 2 * np.cross(u, v)
    return v + q[:, :1] * c + np.cross(u, c)


@dataclass
class Log:
    """One row per millisecond. SI units, poses as x y z and a quaternion with w first."""

    t: np.ndarray
    q: np.ndarray
    tau: np.ndarray
    wrench: np.ndarray
    """force and moment on the part about its tip, axes of the feature"""
    tool: np.ndarray
    reference: np.ndarray
    """where the controller wants the tool"""
    tip: np.ndarray
    """true position of the part's tip, seen from the feature it goes to"""
    depth: np.ndarray
    sigma: np.ndarray
    """of the belief, nan while there is none"""
    state: np.ndarray
    """index into STATES"""
    poses: dict
    """true pose of the board and of every part"""


def leaned(rows, tilt, seed):
    """What a camera sees that has the way all faces look wrong by one turn, up to `tilt` about x and about y."""
    rows, turn = np.reshape(rows, (-1, 8)).copy(), np.array([1.0, 0, 0, 0])
    mujoco.mju_quatIntegrate(turn, np.append(np.random.default_rng([seed, 2]).uniform(-tilt, tilt, 2), 0.0), 1.0)
    for i in np.flatnonzero(rows[:, 0] >= 100):
        mujoco.mju_mulQuat(rows[i, 4:], turn, rows[i, 4:].copy())
    return rows.ravel().tolist()


def skill_of(goals):
    return SKILL[goals[0]["pred"]] if len(goals) == 1 else "board"


def tuned(skill, search, tuning=None):
    """How a blind search goes: `lean` in rad with its low side `ahead` on the curve, or rolling, `pitch` in m, 0 for two clearances
    and at least 0.2 mm, and `speed` in m/s. Left to the engine, which has settings for every skill, when a job needs several."""
    if search == "belief":
        return None
    return _core.BLIND.get(skill, {}).get(search, {}) | {k: float(v) for k, v in (tuning or {}).items()} or None


def misjudged(manifest, by):
    """The manifest of somebody who measured the thinner half of every mate wrong."""
    known = {k: [dict(x) for x in manifest[k]] for k in ("parts", "fixtures")}
    for g in manifest["goals"]:
        pair = [x for x in known["parts"] + known["fixtures"] if x["name"] in (g.get("part"), g["feature"])]
        disc = next((x for x in pair if "disc_radius" in x), None)
        if disc:
            disc["disc_radius"] += by
            for x in pair:
                if "opening_radius" in x:
                    x["opening_radius"] = max(x["opening_radius"], disc["disc_radius"] + 2e-5)
    return manifest | known


class Bench(Stage):
    """A job in MuJoCo, one control period of 1 ms per `tick`.

    job: a name out of JOBS, a .json file, or a dict with `scene` and if needed `goals` and `options`
    search: "belief", "spiral" or "lissajous"
    clearance: per side, in m
    camera_error: largest error of the camera on x and on y, in m
    friction: of parts and board, 0.3 if the scene does not say
    noise: factor on the noise of the force sensor, 0.05 N and 2 mNm in every sample
    misfit: by how much the skill takes the peg, the shaft or the bolt for thicker than it is, in m
    tilt: how wrong the camera is about the way the faces look, at most, about x and about y in rad
    tuning: of the spiral and the Lissajous figure, as far as it is not to be the usual one: `lean` in rad, `ahead` to keep its low
        side in the direction of travel instead of rolling it, `pitch` between their turns in m, `speed` in m/s
    scatter: move board and parts by the seed
    disturb: a list of pushes, dicts with `body`, `t` and `for` in s, and `force` in N, or `to` or `by` in m
    log: keep what `Log` holds
    """

    def __init__(
        self,
        job: str | Path | dict,
        seed: int = 1,
        *,
        search: str | None = None,
        clearance: float | None = None,
        camera_error: float | None = None,
        friction: float | None = None,
        noise: float = 1.0,
        misfit: float = 0.0,
        tilt: float = 0.0,
        tuning: dict | None = None,
        scatter: bool = False,
        disturb: Iterable[dict] = (),
        log: bool = False,
    ):
        job = load(job)
        given = {k: v for k, v in (("search", search), ("camera_error", camera_error)) if v is not None}
        self.options = o = {"search": "belief", "camera_error": 0.005} | job.get("options", {}) | given
        if o["search"] not in SEARCH:
            raise ValueError(f"search = {o['search']!r}: it is one of {', '.join(SEARCH)}")
        if not 0 <= o["camera_error"] <= 0.03:
            raise ValueError(f"camera_error = {o['camera_error']}: metres, at most 0.03")
        scene = scene_of(job, clearance, friction)
        super().__init__(scattered(scene, seed) if scatter else scene, _core.PANDA_XML)
        m, d = self.m, self.d
        self.seed, self.band, self.noise, self.misfit, self.tilt = seed, o["camera_error"], noise, misfit, tilt
        self.job_json = dumps({"goals": self.goals, "options": o})
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        self.believed = dumps(misjudged(self.manifest, misfit)) if misfit else self.manifest_json
        self.engine = _core.Engine(_core.ARM_JSON, self.believed, self.job_json, seed)
        self.given = {"search": SEARCH[o["search"]], "camera_error": self.band, "ft_noise": noise}
        self.tuning = tuned(skill_of(self.goals), o["search"], tuning)
        self.given |= {f"search_{k}": v for k, v in (self.tuning or {}).items()}
        for k, v in self.given.items():
            self.engine.set_option(k, v)
        self.camera = _core.Camera(self.manifest_json, self.band, seed)
        self.q, self.qd, self.fingers, self.ft, self.ctrl = d.qpos[:7], d.qvel[:7], d.qpos[7:9], d.sensordata[:6], d.ctrl
        self.n, self.force, self.looking, self.seen, self.frames = 0, None, False, [], []
        self.tel = self.engine.telemetry()
        self.rows = np.empty((8192, TEL + 8 * len(self._bodies))) if log else None
        self.pushes = [dict(p) for p in (*job.get("disturb", ()), *disturb)]
        for p in self.pushes:
            if len(p) != 4 or not p.keys() >= {"body", "t", "for"} or not p.keys() & {"force", "to", "by"}:
                raise ValueError(f"disturb: {p}: expected body, t, for and one of force, to, by")
            m.body(p["body"])

    def push(self):
        d, t = self.d, self.d.time
        for p in self.pushes:
            b = self.m.body(p["body"]).id
            if p["t"] <= t < p["t"] + p["for"]:
                if "force" in p:
                    d.xfrc_applied[b, :3] = p["force"]
                    continue
                if "to" not in p:
                    p["to"] = d.xipos[b] + p["by"]
                v = np.zeros(6)
                mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
                d.xfrc_applied[b, :3] = self.m.body_mass[b] * (PULL * (p["to"] - d.xipos[b]) - 2 * math.sqrt(PULL) * v[3:])
            elif t >= p["t"]:
                d.xfrc_applied[b, :3] = 0
        self.pushes = [p for p in self.pushes if t < p["t"] + p["for"]]

    def tick(self) -> bool:
        """Two steps of physics, every 200 ms a camera frame, one step of the engine. False when the physics blew up."""
        d = self.d
        if self.pushes:
            self.push()
        before = d.time
        mujoco.mj_step(self.m, d, 2)
        if d.time < before:
            return False
        sense = [d.time, *self.q.tolist(), *self.qd.tolist(), float(self.fingers.sum()), *self.ft.tolist()]
        if self.n % 200 == 0:
            self.seen = self.camera.observe(self.truth().ravel().tolist())
            if self.tilt:
                self.seen = leaned(self.seen, self.tilt, self.seed)
            self.engine.observe(self.seen)
            self.frames.append([self.n, self.seen])
            if np.abs(d.xpos[self._bodies]).max() > 5:
                return False
        cmd = self.engine.tick(sense)
        self.tel = self.engine.telemetry()
        self.ctrl[:] = cmd[:8]
        if cmd[8] != self.force:
            self.force = cmd[8]
            self.m.actuator_forcerange[7] = -self.force, self.force
        if (cmd[9] > 0) != self.looking:
            self.looking = not self.looking
            if self.looking:
                self.camera.relook()
        if self.rows is not None:
            if self.n == len(self.rows):
                self.rows = np.concatenate([self.rows, np.empty_like(self.rows)])
            row = self.rows[self.n]
            row[:TEL] = sense + cmd + self.tel
            row[TEL:] = self.truth().ravel()
        self.n += 1
        return True

    def status(self) -> str:
        """What the engine makes of it: running, success or failure."""
        s = json.loads(self.engine.tree())["status"]
        return s if s in ("success", "failure") else "running"

    def events(self) -> list[dict]:
        """What happened since the last call: t, kind, skill, detail."""
        return [e | {"t": round(e["t"], 3)} for e in json.loads(self.engine.drain_events())]

    @property
    def log(self) -> Log | None:
        """What there is so far, None without `log`."""
        if self.rows is None:
            return None
        x = self.rows[: self.n]
        tel = x[:, CMD:TEL]
        poses = {b["name"]: x[:, TEL + 8 * i + 1 : TEL + 8 * i + 8] for i, b in enumerate(self.manifest["bodies"])}
        frame, board = np.array(self.feature()["frame"]), poses["board"]
        part = poses.get(self.goals[0].get("part"), tel[:, 11:18])
        tip = turned(board[:, 3:], part[:, :3] - board[:, :3], back=True) - frame[:3]
        return Log(
            t=x[:, 0],
            q=x[:, 1:8],
            tau=x[:, SENSE : SENSE + 7],
            wrench=tel[:, 5:11],
            tool=tel[:, 11:18],
            reference=tel[:, 18:25],
            tip=tip,
            depth=tel[:, 25],
            sigma=np.where(tel[:, 27] > 0, tel[:, 27], np.nan),
            state=tel[:, 3].astype(int),
            poses=poses,
        )

    def save(self, path):
        """PATH.json and PATH.f64: all that the engine was given and gave back, 22 and 10 numbers per tick."""
        if self.rows is None:
            raise ValueError("save: this Bench keeps nothing, make it with log=True")
        head = {"manifest": self.believed, "job": self.job_json, "seed": self.seed, "ticks": self.n, "obs": self.frames}
        head["options"] = self.given
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(path.name + ".json").write_text(json.dumps(head))
        self.rows[: self.n, :CMD].astype("<f8").tofile(path.with_name(path.name + ".f64"))
