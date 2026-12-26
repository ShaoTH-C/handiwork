import json
import types
from concurrent.futures import Future

import pytest

from handiwork import _core
from handiwork.bench import USUAL, bench, trial
from handiwork.cli import main
from handiwork.report import Cell, report, wilson
from handiwork.sim import tuned
from handiwork.trial import LIMIT


def row(seed, ok, claimed, reason="", **kw):
    r = {"skill": "insert", "seed": seed, "search": "belief", "clearance": 5e-4, "camera_error": 5e-3, "offset": [0, 0]}
    r["tuning"] = tuned("insert", kw.get("search", "belief"))
    return r | {"ok": ok, "claimed": claimed, "time": 3.0, "path": 0.01, "peak_force": 20.0, "reason": reason} | kw


def test_wilson():
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(200, 200) == pytest.approx((0.9812, 1.0), abs=1e-4)


def test_cell_counts_what_happened():
    crash = {k: v for k, v in row(4, False, False, "fault").items() if k not in ("time", "path", "peak_force", "offset")}
    c = Cell([row(1, True, True), row(2, True, False, "timeout"), row(3, False, True), crash])
    assert (c.n, c.good, c.claimed, c.false, c.missed) == (4, 2, 2, 1, 1)
    assert c.reasons == {"claimed": 1, "fault": 1}


def test_middle_of_all_trials():
    """A search that finds the easy ones only must not look fast."""
    quick = [row(s, True, True, time=1.0, path=0.01) for s in (1, 2)]
    slow = [row(s, True, True, time=9.0, path=0.09) for s in (3, 4)]
    lost = [row(s, False, False, "timeout", time=90.0) for s in (5, 6, 7)]
    half, fewer = Cell(quick + slow + lost).row(), Cell(quick + lost).row()
    assert (half["time"], half["path"], half["curve"]) == (9.0, 0.09, [1.0, 1.0, 9.0, 9.0])
    assert (fewer["time"], fewer["path"], fewer["peak_force"]) == (None, None, 20.0)


def test_report(tmp_path, capsys):
    rows = [
        row(s, s < 3 or k == "belief", True, search=k, clearance=c, camera_error=e)
        for s in (1, 1, 2, 3)
        for k in ("belief", "spiral")
        for c in (1e-3, 1e-4)
        for e in (1e-3, 5e-3)
    ]
    rows.append(row(1, True, True, clearance=1e-4, camera_error=0.0))
    (tmp_path / "insert.jsonl").write_text("\n".join(map(json.dumps, rows)))
    report(tmp_path, tmp_path / "f")
    out = capsys.readouterr().out
    assert "| belief | 0.1 | +-5 | 3 | 100.0 |" in out
    assert "100.0 % (3/3, 43.8-100.0) at 1, +-5" in out
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary) == 9
    cell = next(x for x in summary if (x["search"], x["clearance"], x["error"]) == ("spiral", 1e-4, 5e-3))
    assert (cell["n"], cell["ok"], cell["claimed"], cell["false_claims"], cell["path"]) == (3, 2, 3, 1, 0.01)
    assert cell["low"] == pytest.approx(0.2077, abs=1e-3)
    assert sorted(p.name for p in (tmp_path / "f").iterdir()) == [
        f"{n}-{m}.svg" for n in ("path", "success", "time") for m in ("dark", "light")
    ]


def test_report_names_what_it_leaves_out(tmp_path, capsys):
    three = {k: round(v, 9) for k, v in tuned("insert", "spiral").items()}  # as the command line rounds degrees
    assert three != tuned("insert", "spiral")
    changes = [{"tuning": three}, {"tuning": three | {"pitch": 1.1e-3}}, {"noise": 4.0, "misfit": 2e-4}]
    rows = [row(s, True, True, search="spiral", **c) for c in changes for s in (1, 2)]
    rows += [{**row(s, False, False, "fault"), "note": "ValueError: no such scene"} for s in (3, 4, 5)]
    (tmp_path / "insert.jsonl").write_text("\n".join(map(json.dumps, rows)))
    report(tmp_path)
    out = capsys.readouterr().out
    assert "| spiral | 0.5 | +-5 | 2 | 100.0 |" in out
    line = next(x for x in out.splitlines() if "in no table" in x)
    assert line.startswith("7 trials are in no table: 3 broke off, ValueError: no such scene; 2 with spiral {")
    assert line.endswith("; 2 with noise 4, misfit 0.2")


def test_report_of_sweeps_and_other_robots(tmp_path, capsys):
    usual = {"robot": "panda", "clearance": 1e-4, "friction": 0.3, "noise": 1.0, "misfit": 0.0, "tilt": 0.0, "period": 1e-3, "delay": 0}
    hand = {"robot": "hand", "period": 2e-3}
    changes = [{}, {"noise": 4.0}, {"tilt": 0.034906585}, {"tuning": {"pitch": 1e-3}}, hand, hand | {"period": 8e-3}, hand | {"delay": 2}]
    rows = [row(s, s < 1003 or not c, True, **usual | c) for c in changes for s in (1001, 1002, 1003)]
    (tmp_path / "insert.jsonl").write_text("\n".join(json.dumps(r) for r in rows if r["robot"] == "panda"))
    (tmp_path / "insert-hand.jsonl").write_text("\n".join(json.dumps(r) for r in rows if r["robot"] == "hand"))
    report(tmp_path, tmp_path / "f")
    out = capsys.readouterr().out
    assert '3 trials are in no table: 3 with belief {"pitch": 0.001}' in out
    grid, *factors = out.split("## Against ")
    assert "| panda | belief | 0.1 | +-5 | 3 | 100.0 |" in grid and "| hand | belief | 0.1 | +-5 | 3 | 66.7 |" in grid
    names = [t.splitlines()[0] for t in factors]
    assert names == ["sensor noise, times", "face direction wrong by, ± deg", "period, ms", "delay, periods"]
    assert "| 4 | 3 | 66.7 |" in factors[0] and "| 2 | 3 | 66.7 |" in factors[1] and "| 8 | 3 | 66.7 |" in factors[2]
    drawn = {p.stem.split("-")[0] for p in (tmp_path / "f").iterdir()}
    assert drawn == {"success", "time", "path", "sweeps", "rate"}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary) == len(changes) and {x["robot"] for x in summary} == {"panda", "hand"}


class Here:
    """A pool without processes."""

    def __init__(self, _):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def submit(self, f, *args):
        x = Future()
        x.set_result(f(*args))
        return x


@pytest.fixture
def asked(monkeypatch):
    """What `bench` asks `run` for, which only says that it went well."""
    calls = []

    def run(job, seed, **o):
        if o.get("limit", LIMIT) > 1:
            calls.append((seed, o))
        r = row(seed, True, True, clearance=5e-4) | {k: v for k, v in o.items() if k not in ("scatter", "limit", "log")}
        return types.SimpleNamespace(row=lambda: r)

    monkeypatch.setattr("handiwork.bench.ProcessPoolExecutor", Here)
    monkeypatch.setattr("handiwork.bench.run", run)
    return calls


def test_bench_goes_on_where_it_stopped(tmp_path, asked):
    cells = {"clearance": (5e-4, 1e-4), "camera_error": (5e-3,), "out": tmp_path}
    assert bench("insert", 2, **cells) == 0
    assert bench("insert", 3, **cells) == 0
    rows = [json.loads(line) for line in (tmp_path / "insert.jsonl").read_text().splitlines()]
    assert sorted((r["clearance"], r["seed"]) for r in rows) == [(c, s) for c in (1e-4, 5e-4) for s in (1001, 1002, 1003)]
    # what is as usual is left to the job
    assert "clearance" not in asked[0][1] and asked[1][1]["clearance"] == 1e-4 and "noise" not in asked[0][1]


def test_bench_of_other_robots_and_factors(tmp_path, asked):
    cells = {"clearance": 1e-4, "camera_error": 5e-3, "out": tmp_path}
    assert bench("insert", 1, robot=["panda", "hand"], noise=[1, 4], **cells) == 0
    assert bench("insert", 1, robot="hand", period=[0.002, 0.008], **cells) == 0
    # 1 and 1.0 are the same condition
    assert bench("insert", 1, robot="hand", noise=[1.0, 4.0], **cells) == 0
    rows = {n: [json.loads(line) for line in (tmp_path / f"{n}.jsonl").read_text().splitlines()] for n in ("insert", "insert-hand")}
    assert sorted((r["noise"], r["period"]) for r in rows["insert"]) == [(1, 1e-3), (4, 1e-3)]
    assert sorted((r["noise"], r["period"]) for r in rows["insert-hand"]) == [(1, 2e-3), (1, 8e-3), (4, 2e-3)]
    periods = [o.get("period") for _, o in asked if o["robot"] == "hand"]
    assert sorted(periods, key=str) == [8e-3, None, None]
    with pytest.raises(ValueError, match="unknown condition error"):
        bench("insert", 1, error=5e-3, out=tmp_path)
    with pytest.raises(ValueError, match="tuning is for panda"):
        bench("insert", 1, robot="hand", search="spiral", tuning={"pitch": 1e-3}, **cells)
    with pytest.raises(ValueError, match="period is for hand"):
        bench("insert", 1, robot=["hand", "ur5e"], period=4e-3, **cells)
    with pytest.raises(ValueError, match="delay is for hand, ur5e, ur5e-pose"):
        bench("insert", 1, delay=1, **cells)


def test_setting_of_a_blind_search_is_in_the_row(tmp_path, asked):
    cells = {"clearance": 1e-4, "camera_error": 5e-3, "out": tmp_path}
    assert bench("insert", 1, search=["belief", "spiral"], **cells) == 0
    assert bench("insert", 1, search="spiral", tuning={"pitch": 1.2e-3}, **cells) == 0
    rows = [json.loads(line) for line in (tmp_path / "insert.jsonl").read_text().splitlines()]
    settings = {json.dumps(r.get("tuning")) for r in rows}
    usual = _core.BLIND["insert"]["spiral"]
    assert settings == {"null", json.dumps(usual), json.dumps(usual | {"pitch": 1.2e-3})}
    assert [o.get("tuning") for _, o in asked].count(None) == 2


def test_other_limits_are_other_trials(tmp_path, asked, capsys):
    cells = {"clearance": 1e-4, "camera_error": 5e-3, "out": tmp_path}
    for limit in (10, 90, 10.0):
        assert bench("insert", 2, limit=limit, **cells) == 0
    assert [o.get("limit") for _, o in asked] == [10, 10, None, None]
    report(tmp_path)
    out = capsys.readouterr().out
    assert "| belief | 0.1 | +-5 | 2 | 100.0 |" in out and "2 trials are in no table: 2 with a limit of 10 s" in out


def test_published_numbers_next_to_ours(tmp_path, capsys):
    """Ours is told the position with an error, so the error of what they are told picks the cell."""
    rows = [row(1, True, True, clearance=2.5e-4, camera_error=e) for e in (1e-3, 2.5e-3, 1.25e-2)]
    (tmp_path / "insert.jsonl").write_text("\n".join(map(json.dumps, rows)))
    report(tmp_path)
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("| insert | IndustReal")]
    assert ["+-1," in lines[0], "+-2.5," in lines[1]] == [True, True]


class Panic(BaseException):
    """as pyo3 raises it"""


def test_panic_is_a_failed_trial(monkeypatch):
    def run(*_, **__):
        raise Panic("index out of bounds")

    monkeypatch.setattr("handiwork.bench.run", run)
    r = trial("insert", USUAL, USUAL | {"clearance": 1e-4, "period": 1e-3}, 7)
    assert (r["seed"], r["clearance"], r["ok"], r["reason"]) == (7, 1e-4, False, "fault") and "out of bounds" in r["note"]


def test_condition_that_can_not_be_had(tmp_path):
    with pytest.raises(ValueError, match="friction = 1.3: expected a coefficient between 0.01 and 1"):
        bench("insert", 1, clearance=1e-4, camera_error=5e-3, friction=[0.3, 1.3], out=tmp_path)
    with pytest.raises(ValueError, match="delay = -1: whole periods, 0 or more"):
        bench("insert", 1, robot="hand", clearance=1e-4, camera_error=5e-3, delay=-1, out=tmp_path)
    assert not list(tmp_path.glob("*.jsonl"))


def test_command_line(tmp_path, capsys):
    record = tmp_path / "r"
    assert main(["run", "insert", "--seed", "2", "--clearance", "0.25", "--error", "2.5", "--json", "--record", str(record)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r["seed"], r["clearance"], r["camera_error"], r["ok"]) == (2, 2.5e-4, 2.5e-3, True)
    assert (tmp_path / "r.f64").stat().st_size % 256 == 0
    assert main(["run", "insert", "--limit", "0.5"]) == 1
    assert "failed after 0.50 s (timeout)" in capsys.readouterr().out
    assert main(["run", "insert", "--robot", "hand", "--clearance", "0.1", "--period", "4", "--delay", "1", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r["robot"], r["period"], r["delay"], r["ok"], r["claimed"], r["reason"]) == ("hand", 4e-3, 1, True, True, "")
    assert main(["run", "insert", "--delay", "1"]) == 2 and "for the other robots" in capsys.readouterr().err
    assert main(["run", "nothing"]) == 2 and "no job 'nothing'" in capsys.readouterr().err
    assert main(["run", "insert", "--robot", "hand", "--lean", "3"]) == 2 and "are for the panda" in capsys.readouterr().err
    assert main(["run", "board", "--robot", "hand"]) == 2 and "4 goals" in capsys.readouterr().err
    assert main(["report", str(tmp_path)]) == 2 and "no trials" in capsys.readouterr().err
