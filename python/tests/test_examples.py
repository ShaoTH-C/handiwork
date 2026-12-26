import os
import re
import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"
MENAGERIE = os.environ.get("MENAGERIE")  # a copy of github.com/google-deepmind/mujoco_menagerie


@pytest.mark.skipif(not EXAMPLES.exists(), reason="no repository around")
@pytest.mark.parametrize(("name", "says"), [("own_robot", "insert: done in"), ("search_alone", r"(24\.9|25\.0)\d mm deep")])
def test_example(name, says, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    assert re.search(says, capsys.readouterr().out)


@pytest.mark.skipif(not MENAGERIE, reason="MENAGERIE is not set")
def test_arm_of_the_menagerie(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["menagerie_arm.py", str(Path(MENAGERIE, "kuka_iiwa_14", "iiwa14.xml"))])
    runpy.run_path(str(EXAMPLES / "menagerie_arm.py"), run_name="__main__")
    assert "insert: done in" in capsys.readouterr().out
