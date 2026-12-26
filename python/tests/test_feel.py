import numpy as np
import pytest

import handiwork as hw

R, OPEN = 8e-3, 8.1e-3


def rim(gap, u):
    """Where a disc that leans towards u touches the face with the opening at `gap` from its centre."""
    k = R * u
    d = np.hypot(*gap)
    if np.hypot(*(k - gap)) >= OPEN or d < 1e-9:
        return k
    n = gap / d
    x = (d * d + R * R - OPEN * OPEN) / (2 * d)
    y = np.sqrt(max(0, R * R - x * x))
    return x * n + np.copysign(y, u[1] * n[0] - u[0] * n[1]) * np.array([-n[1], n[0]])


def matrix(xy, lean, z):
    t = np.eye(4)
    axis = np.array([*lean, np.sqrt(1 - lean @ lean)])
    x = np.cross([0, 1, 0], axis)
    x /= np.linalg.norm(x)
    t[:3, :3] = np.column_stack([x, np.cross(axis, x), axis])
    t[:3, 3] = [*xy, z]
    return t


def search(goal, as_matrix, **options):
    """No physics: the part is where the search wants it."""
    feel = hw.Feel(R, OPEN, 5e-3, **options)
    rng = np.random.default_rng(0)
    xy, lean, ms = np.zeros(2), np.zeros(2), 0
    while np.hypot(*(goal - xy)) > 6e-4 and ms < 10_000:
        angle = np.hypot(*lean)
        u = lean / angle if angle > 0 else np.array([1.0, 0])
        k = rim(goal - xy, u)
        tip = matrix(xy, lean, angle * (k @ u))
        f = 5.0
        c = k + rng.normal(0, 5e-4, 2)
        wrench = np.array([0, 0, f, f * c[1], -f * c[0], 0])
        if not as_matrix:
            q = np.array([1 + tip[0, 0] + tip[1, 1] + tip[2, 2], tip[2, 1] - tip[1, 2], tip[0, 2] - tip[2, 0], tip[1, 0] - tip[0, 1]])
            tip = np.concatenate([tip[:3, 3], q / np.linalg.norm(q)])
        x, y, *lean = feel.update(tip, wrench)
        xy, lean, ms = np.array([x, y]), np.array(lean), ms + 1
    return feel, xy, ms


@pytest.mark.parametrize("as_matrix", [True, False])
def test_finds_the_hole(as_matrix):
    goal = np.array([3.1e-3, -2.4e-3])
    feel, xy, ms = search(goal, as_matrix)
    assert ms < 4000 and feel.rolls >= 1
    assert xy == pytest.approx(goal, abs=7e-4)
    assert feel.position == pytest.approx(goal, abs=1.5e-3)
    assert feel.sigma < 1.5e-3 and np.hypot(*feel.offset) < 1e-3


def test_both_forms_of_a_pose_agree():
    a, b = (search(np.array([2e-3, 1e-3]), m) for m in (True, False))
    assert a[2] == b[2] and a[0].position == pytest.approx(b[0].position, abs=1e-9)


def test_grid_is_a_distribution():
    feel, *_ = search(np.array([-2e-3, 3e-3]), True)
    x, y, p = feel.grid()
    assert p.shape == (len(y), len(x)) and p.sum() == pytest.approx(1, abs=1e-4)
    mean = np.array([p.sum(axis=0) @ x, p.sum(axis=1) @ y])
    assert mean == pytest.approx(np.add(feel.position, feel.offset), abs=2e-4)


def test_caught_is_a_drop():
    feel = hw.Feel(R, OPEN, 5e-3)
    for z in [0.0] * 20 + [-2e-3] * 20:
        assert not feel.caught
        feel.update([0, 0, z, 1, 0, 0, 0], [0, 0, 5, 0, 0, 0])
        if z < 0 and feel.caught:
            break
    assert feel.caught


def test_slower_loop_is_the_same_search():
    fast, slow = hw.Feel(R, OPEN, 5e-3), hw.Feel(R, OPEN, 5e-3, dt=4e-3)
    for _ in range(100):
        a = [fast.update(np.eye(4), [0, 0, 5, 0, 0, 0]) for _ in range(4)]
        assert slow.update(np.eye(4), [0, 0, 5, 0, 0, 0]) == a[-1]


def test_spiral_grows():
    feel = hw.Feel(R, OPEN, 5e-3, strategy="spiral", centre=[0.01, 0.02])
    r = [np.hypot(x - 0.01, y - 0.02) for x, y, *_ in (feel.update(np.eye(4), [0, 0, 5, 0, 0, 0]) for _ in range(3000))]
    assert r[-1] > 1e-3 and max(np.diff(r)) < 2e-5


def test_told_where_it_went_in():
    feel = hw.Feel(R, OPEN, 5e-3)
    feel.inside([1e-3, -2e-3])
    assert feel.position == pytest.approx((1e-3, -2e-3), abs=1e-5) and feel.sigma < 1e-4


WRONG = [
    ((OPEN, R, 5e-3), {}, "the opening is the larger one"),
    ((8, 8.1, 5), {}, "metres"),
    ((R, OPEN, 5), {}, "band = 5"),
    ((R, OPEN, 5e-3), {"strategy": "helix"}, "belief, spiral or lissajous"),
    ((R, OPEN, 5e-3), {"dt": 1.5e-3}, "whole number of milliseconds"),
]


@pytest.mark.parametrize(("args", "options", "message"), WRONG)
def test_wrong_input(args, options, message):
    with pytest.raises(ValueError, match=message):
        hw.Feel(*args, **options)


def test_wrong_pose():
    feel = hw.Feel(R, OPEN, 5e-3)
    with pytest.raises(ValueError, match="w first"):
        feel.update([0, 0, 0], np.zeros(6))
    with pytest.raises(ValueError, match="not finite"):
        feel.update(np.eye(4), [0, 0, np.nan, 0, 0, 0])
