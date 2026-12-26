import re
import runpy
from pathlib import Path

import pytest

README = Path(__file__).parents[2] / "README.md"


@pytest.mark.skipif(not README.exists(), reason="no repository around")
def test_the_first_lines_somebody_runs(tmp_path):
    block = re.search(r"## Use\n+```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)[1]
    (tmp_path / "use.py").write_text(block, encoding="utf-8")
    space = runpy.run_path(str(tmp_path / "use.py"))
    robot, done = space["robot"], space["done"]
    assert done.ok and robot.judge() == [1], done
    assert done.at[:3] == pytest.approx(robot.mate()[:3, 3], abs=1e-3)
