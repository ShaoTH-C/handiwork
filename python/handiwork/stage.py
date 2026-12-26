"""A scene with a robot in it, in MuJoCo."""

import json

import mujoco
import numpy as np

from . import _core
from .scene import dumps

NOISE = np.repeat([0.05, 0.002], 3)  # N and Nm, standard deviation of one sample at 1 kHz


class Unstable(RuntimeError):
    """The physics blew up."""


def matrix(pose) -> np.ndarray:
    """4 x 4, from x y z and a quaternion with w first."""
    t, r = np.eye(4), np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(pose[3:], float))
    t[:3, :3], t[:3, 3] = r.reshape(3, 3), pose[:3]
    return t


class Stage:
    """Board, fixtures and parts of `spec` next to the robot of the MJCF text `world`, and what is true about them.

    The robot has a site `tcp` between its fingers, z out of the hand and y the way they close.
    """

    def __init__(self, spec: dict, world: str):
        self.spec = spec
        self.mjcf, self.manifest_json = _core.build(dumps(spec), world)
        self.manifest = json.loads(self.manifest_json)
        self.goals = self.manifest["goals"]
        if not self.goals:
            raise ValueError("nothing to do: no part of the scene fits a fixture on the board")
        self.m = mujoco.MjModel.from_xml_string(self.mjcf)
        self.d = mujoco.MjData(self.m)
        self._ids = np.array([[b["id"]] for b in self.manifest["bodies"]], float)
        self._bodies = [self.m.body(b["body"]).id for b in self.manifest["bodies"]]
        self._tcp = self.m.site("tcp").id

    def _goal(self, part):
        """The goal of a part, the first one by default, and the part as the manifest describes it."""
        goal = next((g for g in self.goals if part in (None, g["part"])), None)
        if goal is None:
            raise ValueError(f"part = {part!r}: the parts with a goal are {', '.join(g['part'] for g in self.goals)}")
        return goal, next(p for p in self.manifest["parts"] if p["name"] == goal["part"])

    def step(self, n: int) -> None:
        before = self.d.time
        mujoco.mj_step(self.m, self.d, n)
        if self.d.time < before or np.abs(self.d.xpos[self._bodies]).max() > 5:
            raise Unstable("the physics blew up")

    def tool(self) -> np.ndarray:
        """4 x 4, the point between the fingers in the base."""
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = self.d.site_xmat[self._tcp].reshape(3, 3), self.d.site_xpos[self._tcp]
        return t

    def twist(self) -> np.ndarray:
        """Its velocity, linear first, along the axes of the base."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self._tcp, v, 0)
        return np.roll(v, 3)

    def truth(self) -> np.ndarray:
        """Rows of id, x y z and quaternion for the board, the parts and what moves on the board."""
        return np.hstack([self._ids, self.d.xpos[self._bodies], self.d.xquat[self._bodies]])

    def judge(self) -> list[float]:
        """For every goal 1 when the true poses meet it."""
        mujoco.mj_kinematics(self.m, self.d)
        return _core.judge(self.manifest_json, self.truth().ravel().tolist())

    def feature(self, goal=None) -> dict:
        """The fixture that a goal, by default the first one, is about, as the manifest describes it."""
        name = (goal or self.goals[0])["feature"]
        return next(f for f in self.manifest["fixtures"] if f["name"] == name)

    def mate(self, goal=None) -> np.ndarray:
        """4 x 4, where that fixture really is in the base, z out of its face."""
        b = self.d.body("board")
        return matrix([*b.xpos, *b.xquat]) @ matrix(self.feature(goal)["frame"])
