import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import handiwork as hw
from handiwork import _core

HOME = [0.0, -0.311015, 0.0, -2.347423, 0.0, 2.036408, 0.785398]


def public(x):
    return {n for n in dir(x) if not n.startswith("_")}


def test_stub_matches_the_module():
    tree = ast.parse(Path(_core.__file__).with_name("_core.pyi").read_text())
    top = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef | ast.FunctionDef)}
    names = {n.target.id for n in tree.body if isinstance(n, ast.AnnAssign)} - {"Floats", "Pose"}
    assert set(top) | names == public(_core)
    for name, node in top.items():
        if isinstance(node, ast.ClassDef):
            members = {n.name for n in node.body if isinstance(n, ast.FunctionDef)} | {
                n.target.id for n in node.body if isinstance(n, ast.AnnAssign)
            }
            assert members - {"__init__"} == public(getattr(_core, name)), name


def test_everything_public_is_there_and_documented():
    for name in hw.__all__:
        x = getattr(hw, name)
        assert not callable(x) or x.__doc__, name


def test_python_without_docstrings():
    subprocess.run([sys.executable, "-OO", "-c", "import handiwork"], check=True, cwd=Path(hw.__file__).parents[1])


def test_toppra():
    way = np.array([[0] * 7, [0.5, 0.2, 0, -0.3, 0, 0.1, 0], [1, 0, 0.2, -0.5, 0.3, 0, 0.4]], float)
    t, q, qd, qdd = hw.toppra(way, [2.0] * 7, [8.0] * 7)
    assert np.allclose(np.diff(t), 1e-3) and q.shape == qd.shape == qdd.shape == (len(t), 7)
    assert q[0] == pytest.approx(way[0]) and q[-1] == pytest.approx(way[-1], abs=1e-6)
    assert abs(qd).max() < 2.001 and abs(qdd).max() < 8.01
    assert np.gradient(q, t, axis=0)[1:-1] == pytest.approx(qd[1:-1], abs=0.02)
    with pytest.raises(ValueError):
        hw.toppra(way, [0.0] * 7, [8.0] * 7)
    way[1, 1] = np.nan
    with pytest.raises(ValueError, match="have to be finite numbers"):
        hw.toppra(way, [2.0] * 7, [8.0] * 7)


def test_arm_takes_a_dict():
    arm = hw.Arm()
    assert arm.fk(HOME)[:3] == pytest.approx([0.45, 0, 0.35], abs=1e-3)
    sense = [0.0, *HOME, *[0] * 7, 0.08, *[0] * 6]
    tau, state = arm.update(sense, {"joint": {"q": HOME, "qd": [0] * 7, "qdd": [0] * 7}})
    assert tau == pytest.approx(arm.bias(HOME, [0] * 7), abs=0.5)
    assert state["tool"] == pytest.approx(arm.fk(HOME))
    with pytest.raises(ValueError, match="setpoint"):
        arm.update(sense, {"joints": {}})
