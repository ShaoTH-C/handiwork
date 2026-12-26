import json

import numpy as np
import pytest

import handiwork as hw
from handiwork import _core
from handiwork.scene import load, scattered
from handiwork.stage import matrix

ROW = """skill seed robot search clearance camera_error friction noise misfit tilt period delay limit tuning offset ok claimed time path
    peak_force rolls attempts reason"""
SCENE = load("insert")["scene"]


@pytest.fixture(scope="module")
def bench():
    b = hw.Bench("insert", 1, log=True)
    return b, hw.run(b)


def test_insert(bench):
    run = bench[1]
    assert run.ok and run.claimed and run.attempts == 1, run
    assert list(run.row()) == ROW.split()
    assert (run.robot, run.search, run.clearance, run.camera_error, run.friction) == ("panda", "belief", 5e-4, 5e-3, 0.3)
    assert 0 < np.hypot(*run.offset) < 7.1e-3
    assert [e["skill"] for e in run.events if e["kind"] == "skill_end"] == ["pick", "insert"]


def test_log(bench):
    b, run = bench
    log = run.log
    assert len(log.t) == b.n and np.allclose(np.diff(log.t), 1e-3)
    assert log.tip[-1] == pytest.approx([0, 0, -0.025], abs=6e-4)
    assert log.state.max() == hw.STATES.index("seated")
    assert np.nanmax(log.sigma) > 2e-3 > np.nanmin(log.sigma)
    # the push aside once round pulls with the reference
    before = log.t < next(e["t"] for e in run.events if e["detail"] == "check")
    assert np.abs(log.tool[before, :2] - log.reference[before, :2]).max() < 0.01
    assert log.poses["peg16"][0, :3] == pytest.approx([0.45, 0.22, 0], abs=1e-3)


def test_a_pause_stops_the_push(bench):
    start = next(e["t"] for e in bench[1].events if e["detail"] == "push")
    push = {"body": "link4", "t": start + 0.05, "for": 0.3, "force": [0, 60, 0]}
    run = hw.run("insert", 1, disturb=[push], log=True)
    held = next(e["t"] for e in run.events if e["detail"] == "hold")
    tip = run.log.tip[(run.log.t > held + 0.05) & (run.log.t < held + 0.3), 2]
    assert run.ok and tip[0] < -2e-3 and np.ptp(tip) < 1e-3, (run, 1e3 * tip[0], 1e3 * np.ptp(tip))


def test_replay_is_exact(bench, tmp_path):
    bench[0].save(tmp_path / "run")
    head = json.loads((tmp_path / "run.json").read_text())
    data = np.fromfile(tmp_path / "run.f64", "<f8").reshape(-1, 32)
    assert len(data) == head["ticks"]
    engine = hw.Engine(hw.ARM_JSON, head["manifest"], head["job"], head["seed"])
    for k, v in head["options"].items():
        engine.set_option(k, v)
    seen = dict(head["obs"])
    for i, r in enumerate(data):
        if i in seen:
            engine.observe(seen[i])
        assert engine.tick(r[:22].tolist()) == r[22:].tolist(), f"tick {i}"


def test_disturb():
    push = {"body": "board", "t": 0.1, "for": 1.0, "by": [0.05, 0.0, 0.0]}
    lift = {"body": "part_peg16", "t": 0.2, "for": 0.5, "force": [0.0, 0.0, 2.0]}
    b = hw.Bench("insert", disturb=[push, lift])
    board, peg = b.m.body("board").id, b.m.body("part_peg16").id
    x, z, top = b.d.xpos[board, 0], b.d.xpos[peg, 2], 0.0
    while b.d.time < 1.2:
        assert b.tick()
        top = max(top, b.d.xpos[peg, 2])
    # friction holds the last 8 kg * g / (300 N/m per kg * 8 kg) = 33 mm
    assert b.d.xpos[board, 0] - x == pytest.approx(0.05 - 9.81 / 300, abs=2e-3)
    assert top > z + 0.05
    assert not b.pushes and not b.d.xfrc_applied.any()
    assert push == {"body": "board", "t": 0.1, "for": 1.0, "by": [0.05, 0.0, 0.0]}


def test_blow_up_is_a_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes its log to the working directory
    kick = {"body": "part_peg16", "t": 0.05, "for": 0.1, "force": [1e9, 0.0, 0.0]}
    run = hw.run("insert", disturb=[kick], limit=2.0, log=False)
    assert (run.reason, run.ok, run.claimed, run.log) == ("sim_unstable", False, False, None)
    assert run.time < 1.0


def test_what_makes_it_harder(tmp_path):
    b = hw.Bench("insert", 3, log=True, noise=0.0, friction=0.2, misfit=5e-5, tilt=0.02, search="spiral", tuning={"pitch": 1.2e-3})
    assert b.m.geom_friction[b.m.body_geomadr[b.m.body("part_peg16").id], 0] == 0.2
    peg, thicker = (next(p for p in m["parts"] if p["name"] == "peg16") for m in (b.manifest, json.loads(b.believed)))
    assert thicker["disc_radius"] - peg["disc_radius"] == pytest.approx(5e-5)
    assert b.tick()
    rows = np.reshape(b.seen, (-1, 8))
    faces = np.array([matrix(r[1:])[:3, 2] for r in rows if r[0] >= 100])
    lean = np.arccos(faces @ b.mate()[:3, 2])
    assert np.ptp(lean) < 1e-6 and 1e-3 < lean[0] < 0.02 * 2**0.5
    b.save(tmp_path / "run")
    assert json.loads((tmp_path / "run.json").read_text())["options"] == b.given


def test_every_skill_has_a_spiral_of_its_own():
    usual = _core.BLIND
    assert hw.Bench("mesh", search="spiral").tuning == usual["mesh"]["spiral"] != usual["insert"]["spiral"]
    assert hw.Bench("mesh", search="spiral", tuning={"speed": 0.01}).tuning == usual["mesh"]["spiral"] | {"speed": 0.01}
    board = hw.Bench("board", search="spiral")
    assert board.tuning is None and "search_pitch" not in board.given


def test_scatter_is_seeded():
    a, b, c = (scattered(SCENE, s) for s in (1, 1, 2))
    assert a == b != c
    assert np.hypot(*np.subtract(a["board"]["pose"][:2], SCENE["board"]["pose"][:2])) < 0.0213


def test_what_comes_too_late_for_a_bench():
    b = hw.Bench("insert")
    for idle in ({"seed": 2}, {"log": True}, {"search": "spiral"}, {"robot": "hand"}):
        with pytest.raises(TypeError, match=f"{next(iter(idle))}: too late for a Bench"):
            hw.run(b, **idle)


def test_job_for_the_panda_only():
    with pytest.raises(ValueError, match="4 goals: hand starts with one part in the hand"):
        hw.run("board", robot="hand")
    push = [{"body": "board", "t": 0, "for": 1, "force": [0, 0, 1]}]
    with pytest.raises(ValueError, match="disturb is for the panda, nobody pushes hand"):
        hw.run({"scene": SCENE, "disturb": push}, robot="hand")


WRONG = [
    (("inser",), {}, "no job 'inser'"),
    (("insert",), {"search": "helix"}, "belief, spiral, lissajous"),
    (("insert",), {"camera_error": 5}, "metres"),
    (("insert",), {"clearance": 0.1}, "hole_a: clearance = 0.1"),
    (("insert",), {"disturb": [{"body": "board", "t": 0, "for": 1}]}, "force, to, by"),
    (({"scene": SCENE, "option": {}},), {}, "unknown key 'option'"),
    (({"scene": SCENE, "options": {"camera": 1}},), {}, "unknown key 'camera'"),
    (({"scene": {"parts": []}},), {}, "nothing to do"),
    (({"scene": SCENE, "goals": [{"pred": "inserted", "part": "peg16", "tol": 5e-3}]},), {}, "goal: unknown key 'tol'"),
    (("insert",), {"search": "spiral", "tuning": {"lean": 0.25}}, "search_lean = 0.25, but it is 0 to 0.2 rad"),
    (({"scene": {**SCENE, "fixture": []}},), {}, "unknown field `fixture`"),
]


@pytest.mark.parametrize(("args", "options", "message"), WRONG)
def test_wrong_input(args, options, message):
    with pytest.raises(ValueError, match=message):
        hw.Bench(*args, **options)


def test_wrong_name():
    with pytest.raises(TypeError, match="clearence"):
        hw.run("insert", clearence=1e-4)
    with pytest.raises(KeyError, match="part_peg16"):
        hw.Bench("insert", disturb=[{"body": "peg", "t": 0, "for": 1, "force": [0, 0, 1]}])
