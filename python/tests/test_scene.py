import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from handiwork import build
from handiwork.scene import scattered

BOARD = json.loads((Path(__file__).parents[2] / "crates/hw-scene/tests/board.json").read_text())


def load(fixtures=None, parts=None, **change):
    def pick(xs, names):
        return [{**x, **{k: v for k, v in change.items() if k in x}} for x in xs if names is None or x["name"] in names]

    spec = {**BOARD, "fixtures": pick(BOARD["fixtures"], fixtures), "parts": pick(BOARD["parts"], parts)}
    xml, manifest = build(spec, arm=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return m, d, manifest


def run(m, d, steps):
    """Steps with the arm held at its home pose."""
    for _ in range(steps):
        d.ctrl[:7] = d.qfrc_bias[:7] + 200 * (m.key_qpos[0][:7] - d.qpos[:7]) - 20 * d.qvel[:7]
        mujoco.mj_step(m, d)
        yield


def corners(m, d, geom, axis):
    """Vertices of a mesh geom relative to a vertical axis through the point `axis`."""
    k = m.geom_dataid[geom]
    v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    return v @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom] - axis


def bore_radius(m, d, prefix, axis, count):
    """Smallest distance of the staves from the axis, from the chord between the two inner corners."""
    out = []
    for g in range(m.ngeom):
        if m.geom(g).name.startswith(prefix) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            v = corners(m, d, g, axis)[:, :2]
            r = np.hypot(*v.T)
            inner = v[r < r.min() + 1e-6]
            angles = np.sort(np.arctan2(inner[:, 1], inner[:, 0]))
            span = max(angles[-1] - angles[0], 0) if angles[-1] - angles[0] < math.pi else 2 * math.pi - (angles[-1] - angles[0])
            out.append(r.min() * math.cos(span / 2))
    return np.sort(out)[:count]


@pytest.mark.parametrize("c", [1e-3, 5e-4, 1e-4, 5e-5])
def test_hole_clearance(c):
    m, d, manifest = load(["hole_a"], ["peg16"], clearance=c)
    f = manifest["fixtures"][0]
    axis = d.body("board").xpos + f["frame"][:3]
    r = bore_radius(m, d, "fix_hole_a_g", axis, 24)
    peg = m.geom("part_peg16_g0").size[0]
    assert np.abs(r - peg - c).max() < 1e-6
    assert abs(f["opening_radius"] - peg - c) < 1e-9
    top = max(corners(m, d, g, axis)[:, 2].max() for g in range(m.ngeom) if m.geom(g).name.startswith("fix_hole_a_g1"))
    assert abs(top) < 1e-6


def test_bore_clearance():
    m, d, manifest = load(["shaft_2"], ["gear_m"], bore_clearance=2e-4)
    r = bore_radius(m, d, "part_gear_m_g", d.body("part_gear_m").xpos, 24)
    assert np.abs(r - 0.004 - 2e-4).max() < 1e-6
    assert abs(manifest["parts"][0]["opening_radius"] - 0.0042) < 1e-9


def ridges(m, d, prefix, axis):
    """Middle and half thickness of the thread ridge at radius R, taken from one end of every wedge."""
    out = []
    for g in range(m.ngeom):
        if m.geom(g).name.startswith(prefix) and m.geom_contype[g] == 4 and m.geom_conaffinity[g] == 4:
            v = corners(m, d, g, axis)
            a = np.arctan2(v[:, 1], v[:, 0])
            c = v[np.abs(np.angle(np.exp(1j * (a - a[0])))) < 1e-3]
            q = np.hypot(c[:, 0], c[:, 1])
            order = np.lexsort((c[:, 2], q.round(6)))
            out.append((a[0], q[order], c[order, 2]))
    return out


def at_radius(q, z, r):
    t = (r - q[0]) / (q[2] - q[0])
    low, high = z[0] + t * (z[2] - z[0]), z[1] + t * (z[3] - z[1])
    return (low + high) / 2, (high - low) / 2


def test_flanks_and_helix():
    m, d, manifest = load(["bolt"], ["nut24"])
    f, p = manifest["fixtures"][0], manifest["parts"][0]
    pitch, r = f["pitch"], 0.0112
    # first wedges are the tapered starts; the corners of the nut lie further out by 1 / cos(7.5 degrees)
    bolt = [(a, *at_radius(q, z, r)) for a, q, z in ridges(m, d, "fix_bolt_g", d.body("board").xpos + f["frame"][:3])[1:]]
    nut = [(a, *at_radius(q, z, r / math.cos(math.pi / 24))) for a, q, z in ridges(m, d, "part_nut24_g", d.body("part_nut24").xpos)[3:]]
    gap = pitch / 2 - np.array([h for *_, h in bolt]).mean() - np.array([h for *_, h in nut])
    assert np.abs(gap - p["flank_clearance"]).max() < 1e-6

    def start(wedges):
        z = np.array([(mid - pitch * a / (2 * math.pi)) % pitch for a, mid, _ in wedges])
        assert np.ptp(z) < 1e-6
        return z.mean()

    z0 = start(bolt) - start(nut) + pitch / 2
    for told in (f["helix"]["z0"], -pitch * f["lead_phase"] / (2 * math.pi)):
        assert abs((z0 - told + pitch / 2) % pitch - pitch / 2) < 1e-6


def test_parts_rest():
    m, d, _ = load()
    free = [b for b in range(1, m.nbody) if m.body(b).name.startswith(("part", "board", "fix"))]
    start = d.xpos[free].copy()
    pairs = set()
    for _ in run(m, d, 2000):
        pairs |= {tuple(sorted(m.geom_bodyid[g])) for g in d.contact.geom[: d.ncon]}
    assert np.abs(d.xpos[free] - start).max() < 1e-6
    assert np.abs(d.qvel[9:]).max() < 1e-3
    assert all(a == 0 for a, _ in pairs), "a part touches something else than the table"
    assert d.ncon < 24


def test_mass_and_names():
    m, d, manifest = load()
    assert [m.joint(i).name for i in range(9)] == [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
    assert abs(m.body("board").mass[0] - 8) < 1e-9 and m.body("board").jntnum[0] == 1
    for b in manifest["bodies"]:
        assert m.body(b["body"]).id > 0
    assert [b["id"] for b in manifest["bodies"]] == list(range(len(manifest["bodies"])))
    for f in manifest["fixtures"]:
        assert np.allclose(d.site(f"feat_{f['name']}").xpos, d.body("board").xpos + f["frame"][:3])
    peg = manifest["parts"][0]
    assert abs(peg["mass"] - 7850 * math.pi * 0.008**2 * 0.06) < 1e-9
    assert abs(m.body("part_peg16").mass[0] - peg["mass"]) < 1e-9


def test_scattered_parts_lie_as_they_lay():
    half, r = math.radians(15), math.sqrt(0.5)
    scene = {"board": {"pose": [0.52, 0, 0, math.cos(half), 0, 0, math.sin(half)]}, "fixtures": []}
    scene["parts"] = [{"name": "peg", "pose": [0.45, 0.22, 0.008, r, 0, r, 0]}]
    for seed in range(5):
        s = scattered(scene, seed)
        w, z = np.array(s["board"]["pose"])[[3, 6]]
        assert 25 < math.degrees(2 * math.atan2(z, w)) < 35
        assert np.square(s["parts"][0]["pose"][4:6]).sum() == pytest.approx(0.5)


def test_button():
    spec = {"board": BOARD["board"], "fixtures": [{"name": "button", "kind": "button", "at": [0, 0], "travel": 0.004, "force": 6.0}]}
    xml, manifest = build(spec, arm=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    cap, j = m.body("fix_button_cap").id, m.joint("fix_button_cap_j").qposadr[0]
    weight = m.body_mass[cap] * 9.81
    for force, depth in ((0.0, 0.0), (2.9, 0.0), (4.5, 0.002), (5.9, 0.00387), (6.5, 0.004), (0.0, 0.0)):
        d.xfrc_applied[cap, 2] = weight - force
        for _ in run(m, d, 400):
            pass
        assert abs(-d.qpos[j] - depth) < 5e-5, (force, d.qpos[j])
    assert manifest["goals"] == []


def test_panel():
    spec = {"board": BOARD["board"], "fixtures": [{"name": "panel", "kind": "surface", "at": [0.02, 0], "size": [0.12, 0.08]}]}
    xml, manifest = build(spec, arm=True)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    f, at = manifest["fixtures"][0], np.zeros(1, np.int32)
    eye = d.body("board").xpos + f["frame"][:3] + [0.03, -0.02, 0.05]
    assert mujoco.mj_ray(m, d, eye, [0, 0, -1.0], None, 1, -1, at) == pytest.approx(0.05)
    assert m.geom(at[0]).name.startswith("fix_panel")
    assert f["surface_half"] == [0.06, 0.04]


def test_without_an_arm():
    alone, armed = (mujoco.MjModel.from_xml_string(build(BOARD, arm=a).xml) for a in (False, True))
    names = [[m.geom(i).name for i in range(m.ngeom) if m.geom(i).name.startswith(("fix_", "part_"))] for m in (alone, armed)]
    assert names[0] == names[1] and len(names[0]) > 200
    assert alone.nu == 0 and alone.nq == armed.nq - 9
    assert np.array_equal(alone.key_qpos[0], armed.key_qpos[0][9:])
    d = mujoco.MjData(alone)
    mujoco.mj_resetDataKeyframe(alone, d, 0)
    mujoco.mj_step(alone, d, 400)
    assert np.abs(d.qpos - alone.key_qpos[0]).max() < 1e-4


HOLE = {"name": "a", "kind": "hole", "at": [0, 0], "radius": 8e-3, "clearance": 5e-4, "depth": 0.025}
PEG = {"name": "p", "kind": "peg", "radius": 8e-3, "length": 0.06, "pose": [0, 0.2, 0, 1, 0, 0, 0]}
WRONG = [
    ({"fixture": []}, "unknown field `fixture`"),
    ({"board": {"at": [0, 0]}}, "unknown field `at`"),
    ({"fixtures": [HOLE | {"clearence": 1e-4}]}, "a: unknown field `clearence`"),
    ({"fixtures": [{k: v for k, v in HOLE.items() if k != "at"}]}, "a needs `at`"),
    ({"fixtures": [HOLE | {"kind": "slot"}]}, "unknown variant `slot`"),
    ({"fixtures": [HOLE | {"radius": 8}]}, "a: radius = 8 is not a length in metres"),
    ({"fixtures": [HOLE | {"clearance": 0.1}]}, "a: clearance = 0.1"),
    ({"fixtures": [HOLE | {"block": 0.016}]}, "no room for a 17 mm hole"),
    ({"fixtures": [HOLE], "parts": [PEG | {"name": "a"}]}, "two things are called `a`"),
    ({"parts": [PEG], "goals": [{"pred": "inserted", "part": "q"}]}, "no part `q`"),
    ({"parts": [PEG], "goals": [{"pred": "in", "part": "p"}]}, "goal `in`"),
    ({"parts": [PEG], "goals": [{"pred": "pressed", "part": "p"}]}, "goal `pressed`: expected inserted, meshed, threaded"),
    ({"parts": [PEG], "goals": [{"pred": "wiped", "part": "p"}]}, "goal `wiped`"),
    ({"parts": [PEG], "goals": [{"pred": "inserted", "part": "p", "tol": 1e-3}]}, "goal: unknown key 'tol'"),
]


@pytest.mark.parametrize(("spec", "message"), WRONG)
def test_wrong_spec(spec, message):
    with pytest.raises(ValueError, match=message):
        build(spec)


def test_gear_needs_a_shaft():
    with pytest.raises(ValueError, match="needs a shaft"):
        load([], ["gear_m"])
