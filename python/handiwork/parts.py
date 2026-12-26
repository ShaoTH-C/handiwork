"""Parts and what they go to, by the numbers one can measure on them. Metres, and a radius is a radius."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from numbers import Real


class _Measured:
    def __post_init__(self):
        for f in fields(self):
            x = getattr(self, f.name)
            if x is None or f.name == "teeth":
                continue
            zero = f.default == 0
            if not isinstance(x, Real) or not (0 <= x if zero else 0 < x) or x >= 0.25:
                raise ValueError(f"{type(self).__name__}: {f.name} = {x!r}: a length in metres{', 0 or more' if zero else ''}")


@dataclass(frozen=True)
class Peg(_Measured):
    """A round peg or pin with a flat end.

    chamfer: width of the bevel around its end
    """

    radius: float
    chamfer: float = 0.0


@dataclass(frozen=True)
class Hole(_Measured):
    """A round hole in a flat face.

    depth: how far a peg goes in until it stands on the ground or on its shoulder
    chamfer: width of the bevel around the mouth
    face: how far the flat face reaches from the middle of the hole, 3 radii if not given; the search stays on it
    """

    radius: float
    depth: float
    chamfer: float = 0.0
    face: float | None = None


@dataclass(frozen=True)
class Gear(_Measured):
    """A spur gear with a round bore.

    chamfer: width of the bevel around the bore
    """

    bore_radius: float
    module: float
    teeth: int
    chamfer: float = 0.0


@dataclass(frozen=True)
class Shaft(_Measured):
    """A shaft with a flat end, standing up.

    height: of its end over the seat of the gear
    neighbour: how high the teeth of the gear next to it reach over that seat, None when there is none
    chamfer: width of the bevel around its end
    """

    radius: float
    height: float
    neighbour: float | None = None
    chamfer: float = 0.0


@dataclass(frozen=True)
class Nut(_Measured):
    """A hexagon nut with a metric right-hand thread, M24 is Nut(d=24e-3, pitch=3e-3).

    across_flats: 1.5 d if not given
    """

    d: float
    pitch: float
    across_flats: float | None = None


@dataclass(frozen=True)
class Bolt(_Measured):
    """A bolt or stud with a metric right-hand thread, standing up.

    pilot: length of the plain or bevelled end before the thread begins, one pitch if not given
    tip_radius: of its flat end, that of the thread's root if not given
    """

    d: float
    pitch: float
    pilot: float | None = None
    tip_radius: float | None = None


def mates(scene, part: str | None = None) -> tuple:
    """The part of a scene and what it goes to, as `insert`, `mesh` and `thread` take them.

    scene: what `build` returns, a Bench or a simulated robot
    part: its name, if there is more than one
    """
    m = scene.manifest
    goals = [g for g in m["goals"] if g.get("part") and part in (None, g["part"])]
    if len(goals) != 1:
        names = ", ".join(g["part"] for g in m["goals"] if g.get("part"))
        raise ValueError(f"which part? The scene has {names or 'none that goes anywhere'}")
    p = next(p for p in m["parts"] if p["name"] == goals[0]["part"])
    f = next(f for f in m["fixtures"] if f["name"] == goals[0]["feature"])
    if p["kind"] == "peg":
        return Peg(p["radius"]), Hole(round(f["opening_radius"], 9), f["depth"], f["chamfer"], 0.5 * f["block"])
    if p["kind"] == "gear":
        gear = Gear(round(p["opening_radius"], 9), p["module"], p["teeth"])
        return gear, Shaft(f["radius"], f["height"], p["width"] if f["neighbours"] else None)
    return Nut(p["d"], p["pitch"]), Bolt(f["d"], f["pitch"], f["pilot"])


def _peg(p: Peg, h: Hole):
    if p.radius >= h.radius:
        raise ValueError(f"Peg.radius = {p.radius:g} m, Hole.radius = {h.radius:g} m: this peg does not go into this hole")
    disc, face = p.radius - p.chamfer, h.face or 3 * h.radius
    return (
        {"disc_radius": disc, "outer_radius": p.radius},
        {"opening_radius": max(h.radius, disc + 2e-5), "chamfer": h.chamfer, "seat_depth": h.depth, "surface_half": [face, face]},
    )


def _gear(g: Gear, s: Shaft):
    if s.radius >= g.bore_radius:
        raise ValueError(f"Gear.bore_radius = {g.bore_radius:g} m, Shaft.radius = {s.radius:g} m: this gear does not go onto this shaft")
    if g.teeth != int(g.teeth) or g.teeth < 5:
        raise ValueError(f"Gear: teeth = {g.teeth}: a whole number, 5 or more")
    disc, outer = s.radius - s.chamfer, 0.5 * g.module * (g.teeth + 2)
    gear = {"opening_radius": max(g.bore_radius + g.chamfer, disc + 2e-5), "outer_radius": outer, "teeth": int(g.teeth)}
    shaft = {
        "disc_radius": disc,
        "chamfer": s.chamfer + g.chamfer,
        "seat_depth": s.height,
        "surface_half": [outer, outer],
        "neighbours": [],
    }
    if s.neighbour is not None:
        gear["width"] = s.neighbour
        shaft["neighbours"] = [{"id": 0, "teeth": int(g.teeth)}]
    return gear, shaft


def _nut(n: Nut, b: Bolt):
    if abs(n.d - b.d) > 0.02 * b.d or abs(n.pitch - b.pitch) > 0.02 * b.pitch:
        raise ValueError(f"a nut M{1e3 * n.d:g}x{1e3 * n.pitch:g} does not go onto a bolt M{1e3 * b.d:g}x{1e3 * b.pitch:g}")
    outer, p = (n.across_flats or 1.5 * n.d) / math.sqrt(3), b.pitch
    # half a turn of both profiles from the first full section of the bolt to that of the nut
    engage = (p if b.pilot is None else b.pilot) + 1.42 * p
    tip, inside = b.tip_radius or 0.5 * b.d - 0.6134 * p, 0.5 * n.d - 0.5413 * n.pitch
    if tip >= inside:
        raise ValueError(f"Bolt.tip_radius = {tip:g} m: the thread of this nut leaves {inside:.5f} m")
    return (
        {"opening_radius": 0.5 * n.d + 0.12 * p, "outer_radius": outer},
        {
            "disc_radius": tip,
            "seat_depth": engage + p,
            "engage_depth": engage,
            "helix": {"pitch": p, "z0": 0.0},
            "surface_half": [outer, outer],
        },
    )
