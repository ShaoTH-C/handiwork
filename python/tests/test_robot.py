import math

import numpy as np
import pytest

import handiwork as hw
from handiwork import _core
from handiwork.stage import matrix

PEG, HOLE = hw.Peg(radius=8e-3), hw.Hole(radius=8.1e-3, depth=0.025)
NUT = hw.Nut(24e-3, 3e-3)
AT, DOWN = [0.5, 0.1, 0.04], [0.0, 1.0, 0.0, 0.0]


def state(x=0.5, y=0.1, z=0.15, q=DOWN, **more):
    return hw.State(pose=[x, y, z, *q], wrench=[0.0] * 6, **more)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (lambda: hw.Peg(radius=8), "Peg: radius = 8: a length in metres"),
        (lambda: hw.Peg(radius="8 mm"), "radius = '8 mm'"),
        (lambda: hw.Hole(8e-3, 0.025, chamfer=-1e-3), "chamfer = -0.001: a length in metres, 0 or more"),
        (lambda: hw.Insert(hw.Peg(8.1e-3), HOLE, AT, tip=0.045), "Peg.radius = 0.0081 m, Hole.radius = 0.0081 m: this peg does not go"),
        (
            lambda: hw.Mesh(hw.Gear(4e-3, 2e-3, 20), hw.Shaft(4e-3, 0.03), AT, tip=0.02),
            "Gear.bore_radius = 0.004 m, Shaft.radius = 0.004 m",
        ),
        (lambda: hw.Mesh(hw.Gear(4.5e-3, 2e-3, 3), hw.Shaft(4e-3, 0.03), AT, tip=0.02), "teeth = 3: a whole number, 5 or more"),
        (lambda: hw.Thread(hw.Nut(16e-3, 2e-3), hw.Bolt(24e-3, 3e-3), AT, tip=0.01), "a nut M16x2 does not go onto a bolt M24x3"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, period=2), "period = 2: seconds, a whole number of milliseconds"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, period=0.0025), "period = 0.0025"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, error=5), "error = 5: metres, from 0.0001 to 0.03"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, error=5e-5), "error = 5e-05: metres, from 0.0001"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, limit=math.inf), "limit = inf: seconds"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, open_time=0), "open_time = 0: seconds, from 0.05 to 5"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, grip_sigma=(3e-3, 0)), "grip_sigma = .*: two standard deviations in metres"),
        (lambda: hw.Thread(NUT, hw.Bolt(24e-3, 3e-3, tip_radius=11e-3), AT, tip=0.01), "Bolt.tip_radius = 0.011 m: the thread of this nut"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=45), "tip = 45: metres along z of the tool"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=-0.045), "tip = -0.045: metres along z of the tool"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=[0, 0, -0.045, 0, 1, 0, 0]), "tip: z = -0.045: metres in the tool"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=[0, 0, 0.045]), "tip: a pose is x y z and a quaternion"),
        (lambda: hw.Insert(PEG, HOLE, [0.5, 0.1], tip=0.045), "at: a pose is .* or x y z alone for a face that looks up"),
        (lambda: hw.Insert(PEG, HOLE, [*AT, 1, 1, 0, 0], tip=0.045), "not a quaternion of length 1.414"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, search="grid"), "search = 'grid': it is one of belief, spiral, lissajous"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, speed=50), "speed = 50: m/s, from 0.02 to 0.5"),
        (lambda: hw.Insert(PEG, HOLE, AT, tip=0.045, max_force=5), "max_force = 5: N, from 15"),
    ],
)
def test_wrong_numbers_are_refused(wrong, message):
    with pytest.raises(ValueError, match=message):
        wrong()


def test_parts_in_the_wrong_order():
    with pytest.raises(TypeError, match="insert takes a Peg and a Hole, in this order, not Hole and Peg"):
        hw.Insert(HOLE, PEG, AT, tip=0.045)
    with pytest.raises(TypeError, match="not Peg and Shaft"):
        hw.Insert(PEG, hw.Shaft(4e-3, 0.03), AT, tip=0.045)


@pytest.mark.parametrize(
    ("first", "error"),
    [
        # w last, and then this is no turn at all
        (state(q=[1.0, 0.0, 0.0, 0.0]), "the part points 180 degrees away"),
        (state(q=[math.cos(math.radians(115)), math.sin(math.radians(115)), 0, 0]), "the part points 50 degrees away"),
        (state(q=[math.nan] * 4), "and all of it finite"),
        (state(q=[math.nan] * 3), "and all of it finite"),
        (state(x=500, y=100, z=150), "the tool is 531 m away from `at`: metres"),
        (hw.State(pose=[0.5, 0.1, 0.15, *DOWN], wrench=[0.0] * 3), "State.wrench: expected 6 numbers"),
        (hw.State(pose=[0.5, 0.1, 0.15, *DOWN], wrench=[math.nan] * 6), "State.wrench: not a finite number"),
        (state(twist=[0.0] * 3), "State.twist: expected 6 numbers"),
        (state(opening=16.0), "State.opening = 16: metres between the fingers"),
    ],
)
def test_the_first_state_is_checked(first, error):
    with pytest.raises(ValueError, match=error):
        hw.Insert(PEG, HOLE, AT, tip=0.045).tick(first)


@pytest.mark.parametrize("wrist", [None, (-2.8, 2.8)])
def test_thread_needs_the_angle_of_the_wrist(wrist):
    with pytest.raises(ValueError, match="thread needs State.q: joint positions in rad"):
        hw.Thread(NUT, hw.Bolt(24e-3, 3e-3), AT, tip=0.01, wrist=wrist).tick(state())


def test_thread_needs_the_limits_of_the_wrist():

    class NoWrist:
        period = 1e-3

        def read(self):
            return state()

        def write(self, command):
            pass

    with pytest.raises(TypeError, match="thread needs `robot.wrist`"):
        hw.thread(NoWrist(), NUT, hw.Bolt(24e-3, 3e-3), AT, tip=0.01)


def test_poses_in_all_their_forms():
    p = [0.4, -0.1, 0.2, 0.5, -0.5, 0.1, math.sqrt(1 - 0.51)]
    t = matrix(p)
    angle = 2 * math.acos(p[3])
    turn = np.array(p[4:]) / math.sin(angle / 2) * angle
    for form in (p, tuple(p), np.array(p, "f4"), t, t.tolist(), t.T.ravel(), [*p[:3], *turn]):
        assert np.allclose(matrix(_core.pose(form)), t, atol=1e-6), form
    with pytest.raises(ValueError, match="maybe it is transposed"):
        _core.pose(t.T)
    with pytest.raises(ValueError, match="not a rotation"):
        _core.pose(np.diag([1.0, 1, -1, 1]))
    with pytest.raises(ValueError, match="all of it finite"):
        _core.pose(np.diag([math.nan, -1, -1, 1]))


class Scripted:
    """Ends with an error after some periods and keeps what it was told."""

    period, wrist = 0.004, None

    def __init__(self, after):
        self.after, self.told = after, []

    def read(self):
        if len(self.told) == self.after:
            raise ConnectionError("the arm is gone")
        return state()

    def write(self, command):
        self.told.append(command)


def test_the_robot_is_told_to_stand_still_when_something_breaks():
    robot = Scripted(5)
    with pytest.raises(ConnectionError):
        hw.insert(robot, PEG, HOLE, AT, tip=0.045)
    last = robot.told[-1]
    assert len(robot.told) == 6
    assert last.pose == pytest.approx([0.5, 0.1, 0.15, *DOWN]) and not last.twist.any() and last.press is None and last.holding


class Glitch(Scripted):
    """Has a pose that is none for some periods, and a `write` that needs the pose."""

    def __init__(self, after, periods, pose):
        super().__init__(after)
        self.law, self.left, self.pose = hw.Admittance(self.period), periods, pose

    def read(self):
        self.now = state()
        if len(self.told) >= self.after and self.left > 0:
            self.left -= 1
            self.now.pose = self.pose
        return self.now

    def write(self, command):
        self.law.pose(self.now, command)
        self.told.append(command)


@pytest.mark.parametrize("pose", [[0.0] * 7, [0.5, 0.1, 0.15, math.nan, 1, 0, 0], [math.nan] * 7])
def test_a_pose_that_is_none_ends_in_a_stop(pose):
    robot = Glitch(40, 3, pose)
    with pytest.raises(ValueError, match="quaternion|finite"):
        hw.insert(robot, PEG, HOLE, AT, tip=0.045)
    last = robot.told[-1]
    assert robot.told[-2].twist.any() and not last.twist.any() and last.press is None and last.holding
    assert last.pose == pytest.approx([0.5, 0.1, 0.15, *DOWN])


def test_stop_of_a_stepper():
    task = hw.Insert(PEG, HOLE, AT, tip=0.045)
    with pytest.raises(RuntimeError, match="no state with a pose yet"):
        task.stop()
    assert [task.tick(state()).first for _ in range(3)] == [True, False, False]
    with pytest.raises(ValueError, match="State.wrench: not a finite number"):
        task.tick(hw.State([0.5, 0.1, 0.149, *DOWN], [math.nan] * 6))
    assert task.stop().pose == pytest.approx([0.5, 0.1, 0.149, *DOWN]) and not task.stop().twist.any()


def test_after_the_end_it_stays_where_it_ended():
    task = hw.Insert(PEG, HOLE, AT, tip=0.045, limit=5e-3)
    while not task.done:
        last = task.tick(state())
    assert task.result.reason == "timeout" and last.pose == pytest.approx([0.5, 0.1, 0.15, *DOWN])
    assert task.tick(state(x=0.51)).pose == pytest.approx(last.pose)


def test_the_command_has_the_offset_of_the_sensor():
    task, now = hw.Insert(PEG, HOLE, AT, tip=0.045, period=0.01), state()
    now.wrench = [0.5, 0, 3, 0, 0, 0.01]
    assert not task.tick(now).zero.any()
    while task.phase in ("hover", "bias"):
        c = task.tick(now)
        now.pose = c.pose
    assert c.zero == pytest.approx(now.wrench)


@pytest.mark.parametrize("speed", [0.15, 0.03])
def test_speed_of_the_way(speed):
    task, now, fastest = hw.Insert(PEG, HOLE, AT, tip=0.045, period=0.01, speed=speed), state(x=0.45, z=0.2), 0.0
    while task.phase == "hover":
        to = task.tick(now).pose
        fastest = max(fastest, math.dist(to[:3], now.pose[:3]) / task.period)
        now.pose = to
    assert fastest == pytest.approx(speed, rel=0.05)


def test_nothing_in_the_hand():
    task = hw.Insert(PEG, HOLE, AT, tip=0.045)
    task.tick(state(opening=0.0))
    assert task.done and task.result.reason == "empty_grasp", task.result


def test_what_is_no_robot():
    with pytest.raises(TypeError, match="object has no `period`: see handiwork.Robot"):
        hw.insert(object(), PEG, HOLE, AT, tip=0.045)


@pytest.mark.parametrize("job", ["insert", "mesh", "thread"])
def test_mates_of_a_scene(job):
    scene = hw.build(hw.scene.load(job)["scene"])
    part, mate = hw.mates(scene)
    kinds = {"insert": (hw.Peg, hw.Hole), "mesh": (hw.Gear, hw.Shaft), "thread": (hw.Nut, hw.Bolt)}
    assert (type(part), type(mate)) == kinds[job]
    with pytest.raises(ValueError, match="which part"):
        hw.mates(scene, "nothing")
