"""The arm of the cell as a `Robot`."""

import numpy as np

from . import _core
from .hand import inertia
from .robot import Command, State
from .sim import Bench
from .skills import hold
from .stage import NOISE, matrix


class Panda(Bench):
    """The cell of `Bench` from the moment the part hangs over its mate: a `Robot` that takes torques at 1 kHz.

    The engine takes the part from the table and brings it there; `at` is what the camera made of the mate.
    job, seed and options are those of `Bench`, but for search, tuning, misfit, disturb and log: here a skill leads the arm.
    """

    period = 1e-3
    wrist = (-2.8, 2.8)

    def __init__(self, job="insert", seed=1, **options):
        if idle := options.keys() & {"search", "tuning", "misfit", "disturb", "log"}:
            raise TypeError(f"Panda does not take {', '.join(sorted(idle))}: `Bench` does, or the skill that leads the arm")
        super().__init__(job, seed, **options)
        while not any(e["detail"] == "bias" for e in self.events()):
            if not self.tick() or self.status() == "failure" or self.d.time > 30:
                raise RuntimeError(f"seed {seed}: the part never got over its mate")
        m, d = self.m, self.d
        goal = self.goals[0]
        part = next(p for p in self.manifest["parts"] if p["name"] == goal["part"])
        self.at = next(r[1:] for r in np.reshape(self.seen, (-1, 8)) if r[0] == 100 + self.feature()["id"])
        self._rng = np.random.default_rng(seed)

        t, body = self.tool(), d.body(part["body"])
        held = matrix([*body.xpos, *body.xquat])
        tip = min((np.linalg.inv(matrix(g["pose"])) for g in part["grasp"]), key=lambda x: np.abs(t @ x - held).sum())
        self.tip = np.array(_core.pose(tip))
        hand = [m.body(n).id for n in ("hand", "left_finger", "right_finger")]
        mass, sensor = m.body_mass[hand].sum(), np.eye(4)
        com = m.body_mass[hand] @ d.xipos[hand] / mass
        sensor[:3, :3], sensor[:3, 3] = d.site("ft").xmat.reshape(3, 3), d.site("ft").xpos
        self._load = part["mass"], (tip @ [*part["com"], 1])[:3]
        turning = t[:3, :3].T @ inertia(m, d, hand, com)[3:, 3:] @ t[:3, :3]
        self._sensor = _core.Wrist(mass, t[:3, :3].T @ (com - t[:3, 3]), np.linalg.inv(t) @ sensor, inertia=turning)
        self._arm, self._holding = _core.Arm(), False
        self._carry(True)
        self._sense()
        self.write(hold(self._state))

    def read(self) -> State:
        return self._state

    def write(self, command: Command) -> None:
        self._carry(command.holding)
        self.ctrl[7] = command.grip
        self.m.actuator_forcerange[7] = -command.grip_force, command.grip_force
        sense = [self.d.time, *self.q, *self.qd, self.fingers.sum(), *self.ft]
        self.ctrl[:7] = self._arm.update(sense, command)[0]
        self.step(2)
        self._sense()

    def _carry(self, holding):
        if holding != self._holding:
            self._holding = holding
            mass, com = self._load if holding else (0.0, np.zeros(3))
            self._arm.set_payload(mass, com)
            self._sensor.carry(mass, com)

    def _sense(self):
        t, v = self.tool(), self.twist()
        raw = self.noise * NOISE * self._rng.normal(size=6) - self.ft
        self._state = State(t, self._sensor.wrench(raw, t, v), float(self.fingers.sum()), v, self.q.copy())
