"""Mixed calls, including cached standard normals and matched row controls."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from benchmark.stream_bridge import Call, advance, after, continuous, joint_rows, proposals, restore, walk
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("n", [15, 25])
@pytest.mark.parametrize("op", [
    Call("permutation", (("A", "B"), (5, 10))),
    Call("shuffle", (("A", "B"), (5, 10))),
    Call("randint", (1, 6)), Call("choice", (("a", "b", "c"),)),
    Call("choice", ((3, 6, 9), (.1, .3, .6))),
    Call("uniform", (-1., 2.)), Call("binomial", (1, .4)), Call("poisson", (4.,)),
])
def test_odd_cache_and_replay(n, op):
    rng = np.random.RandomState(42)
    rng.normal(3., 2., n)
    state = after(42, [(Call("normal"), n)])
    y = op.draw(rng, 15)
    expected = rng.normal(10., 3., n)
    assert state[3] == 1
    (found, middle), = advance(state, y, [op])
    assert found == op and state[3:] == middle[3:]
    assert expected[0] == 10. + 3.*middle[4]
    np.testing.assert_array_equal(restore(middle).normal(10., 3., n), expected)
    assert not np.array_equal(restore(middle[:3]+(0, 0.)).normal(10., 3., n), expected)
    (path, final), = walk(state, [(y, [op]), (expected, dict(families=("normal",)))])
    assert path[0] == op
    np.testing.assert_array_equal(restore(final).rand(10), rng.rand(10))
    changed = expected.copy()
    changed[-1] += 0.01
    assert not list(continuous(middle, changed))


def test_independent_calls_and_counterexamples():
    rng = np.random.RandomState(42)
    z = rng.randn(25)
    y = rng.permutation(["A"]*10 + ["B"]*15)
    order = np.argsort(z)
    state = after(42, [(Call("normal"), 25)])
    assert list(advance(state, y, proposals(y)))
    assert not list(advance(after(43, [(Call("normal"), 25)]), y, proposals(y)))
    assert list(advance(state, y[order], proposals(y), paired=(z, z[order])))
    assert not list(advance(state, y[order], proposals(y), paired=(z, z)))
    assert joint_rows([[1, 1, 2], ["b", "a", "b"]], [[2, 1, 1], ["b", "a", "b"]])
    assert not joint_rows([[1, 1, 2], ["b", "a", "b"]], [[2, 2, 1], ["b", "a", "b"]])
    with pytest.raises(ValueError):
        joint_rows([y], [y])
    with pytest.raises(ValueError):
        joint_rows([y, z], [y, z[:-1]])
    with pytest.raises(ValueError):
        joint_rows([[1, np.nan], [2, 3]], [[1, np.nan], [2, 3]])
    with pytest.raises(RuntimeError):
        list(walk(state, [(y, proposals(y))], budget=1))
    with pytest.raises(ValueError):
        restore(state[:3])


def test_preserve_numeric_and_text_labels():
    state = after(42, [])
    rng = restore(state)
    labels = rng.choice(np.array([2, "1"], dtype=object), size=20)
    assert len(set(labels)) == 2
    mixed = Call("choice", ((2, "1"),))
    text = Call("choice", (("2", "1"),))
    assert [op for op, _ in advance(state, labels.tolist(), [text, mixed])] == [mixed]
    with pytest.raises(ValueError, match="constant companion"):
        list(advance(state, labels, [mixed], paired=([0]*20, [0]*20)))


def test_proposals_stay_inside_portable_integer_range():
    for op in proposals([-2**31, 2**31-2]):
        if op.kind == "randint":
            lo, hi = op.params
            assert -2**31 <= lo < hi <= 2**31
            op.draw(np.random.RandomState(42), 10)


def test_budget_bounds_generator_consumption():
    def candidates():
        for _ in range(3):
            yield Call("randint", (0, 5))
        pytest.fail("consumed more than budget + 1 proposals")

    with pytest.raises(RuntimeError, match="budget"):
        list(walk(after(42, []), [([0, 1], candidates())], budget=2))
    # A failed first step must leave later generators untouched.
    targets = [([0, 1], []), ([0, 1], candidates())]
    assert not list(walk(after(42, []), targets, budget=20))


def test_uniform_integer_uniform():
    rng = np.random.RandomState(42)
    y = np.round(rng.uniform(.08, .2, 8), 3)
    choices = rng.randint(12, 35, 8)
    z = np.round(rng.uniform(10, 60, 8), 1)
    state = after(42, [])
    targets = [(y, dict(decimals=3)), (choices, [Call("randint", (12, 35))]),
               (z, dict(decimals=1))]
    path, final = next(walk(state, targets))
    assert path[0][0] == path[2][0] == "uniform"
    np.testing.assert_array_equal(restore(final).rand(10), rng.rand(10))
    assert not list(walk(after(43, []), targets))


def test_binary_threshold_is_an_interval():
    from benchmark.stream_bridge import threshold_intervals
    rng = np.random.RandomState(71)
    state = rng.get_state()
    u = rng.rand(100)
    y = u < .7
    (label, low, high, final), = threshold_intervals(state, y)
    assert label and low < .7 <= high
    np.testing.assert_array_equal(y, u < high)
    assert not np.array_equal(y, u < low)
    assert not list(threshold_intervals(state, np.roll(y, 1)))
    assert not list(threshold_intervals(state, [0, None, 1]))
    np.testing.assert_array_equal(restore(final).rand(10), rng.rand(10))


def test_multiple_category_intervals_and_next_anchor():
    from benchmark.stream_bridge import categorical
    rng = np.random.RandomState(42)
    rng.standard_normal(1596)
    rng.normal(27.3, 3.95, 110)
    state = rng.get_state()
    arm = rng.random_sample(110) > .44
    tear = 1 + np.searchsorted([.3455, .79], rng.random_sample(110))
    next_column = rng.normal(11.4, 3.2, 110)
    order, intervals, middle = categorical(state, arm)
    assert order == (False, True)
    assert intervals[0][0] < .44 <= intervals[0][1]
    order, intervals, final = categorical(middle, tear)
    assert order == (1, 2, 3)
    for (low, high), p in zip(intervals, [.3455, .79]):
        assert low < p <= high
    np.testing.assert_array_equal(restore(final).normal(11.4, 3.2, 110), next_column)
    assert categorical(middle, np.roll(tear, 1)) is None
    assert categorical(middle, np.arange(110)) is None
