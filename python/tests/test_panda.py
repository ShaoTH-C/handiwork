import numpy as np
import pytest

import handiwork as hw


def test_options_that_would_do_nothing():
    for idle in ({"search": "spiral"}, {"tuning": {"lean": 0.1}}, {"misfit": 1e-4}, {"log": True}, {"disturb": [{}]}):
        with pytest.raises(TypeError, match=f"Panda does not take {next(iter(idle))}"):
            hw.Panda("insert", **idle)


def test_same_skill_through_python():
    """The engine inserts, and `hw.insert` does it from where the engine has the peg over the hole."""
    ours = hw.run("insert", 3, clearance=1e-4)
    robot = hw.Panda("insert", 3, clearance=1e-4)
    start = robot.d.time
    done = hw.insert(robot, *hw.mates(robot), robot.at, tip=robot.tip, error=5e-3)
    assert ours.ok and done.ok and robot.judge() == [1], (ours, done)
    phases = [e["detail"] for e in done.events if e["kind"] == "phase"]
    theirs = [e["detail"] for e in ours.events if e["kind"] == "phase" and e["skill"] == "insert"]
    assert phases == theirs
    assert robot.d.time - start == pytest.approx(done.time, abs=3e-3)
    assert done.at[:3] == pytest.approx(robot.mate()[:3, 3], abs=5e-4)
    assert done.time == pytest.approx(ours.time, rel=0.35)
    assert done.peak_force == pytest.approx(ours.peak_force, abs=6)
    assert np.abs(robot.q).max() < 2.9
