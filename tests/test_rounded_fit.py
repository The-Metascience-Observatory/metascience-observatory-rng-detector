"""Check the fitted parameters by replaying the original NumPy operations."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

script = Path(__file__).resolve().parents[1] / "benchmark" / "rounded_fit.py"
spec = importlib.util.spec_from_file_location("rounded_fit", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
fit_rounded = module.fit_rounded


def check_fit(z, y, decimals=2, cap=None):
    fit = fit_rounded(z, y, decimals, cap)
    assert fit is not None
    a, b = fit
    assert b > 0
    replay = np.round(a + b * z, decimals)
    if cap is not None:
        replay = np.minimum(replay, cap)
    np.testing.assert_array_equal(replay, y)


@pytest.mark.parametrize("n", [8, 12, 12_005])
def test_rounded_and_capped(n):
    z = np.random.RandomState(42).randn(n)
    y = np.minimum(np.round(99.943192 + 0.0625 * z, 2), 100.1)
    check_fit(z, y, cap=100.1)
    if n == 12_005:
        assert np.count_nonzero(y == 100.1) > 1
        assert fit_rounded(z, y) is None
        y[-1] += 0.01
        assert fit_rounded(z, y, cap=100.1) is None


@pytest.mark.parametrize("decimals", [0, 1, 3, 6])
def test_random_affine_and_unrelated_data(decimals):
    rng = np.random.default_rng(935 + decimals)
    z = rng.standard_normal(128)
    y = np.round(rng.uniform(-80, -15) + rng.uniform(1, 3) * z, decimals)
    check_fit(z, y, decimals)
    assert fit_rounded(-z, y, decimals) is None
    assert fit_rounded(rng.standard_normal(len(z)), y, decimals) is None


def test_cap_removes_only_the_top_upper_bound():
    z = np.array([0., 1., 2., 3., 100., 1000.])
    y = np.array([-4., -3., -2., -1., 0., 0.])
    check_fit(z, y, cap=0.)
    assert fit_rounded(z, y, cap=-1.) is None
    assert fit_rounded(z, y, cap=0.005) is None
    assert fit_rounded(z, y, cap=np.inf) is None


def test_repeated_draw_and_incompatible_monotone_points():
    z = np.array([1., 1., 2., 3., 4.])
    check_fit(z, z)
    assert fit_rounded(z, [1., 1.01, 2., 3., 4.]) is None
    assert fit_rounded(z, [1., 1., 2., 3.3, 4.]) is None


@pytest.mark.parametrize("bad", [
    [], [1.], [1., 1., 1.], [1., np.nan, 3.], [1., 2., np.inf], [[1., 2., 3.]],
])
def test_invalid_inputs(bad):
    good = [1., 2., 3.]
    assert fit_rounded(bad, good) is None
    assert fit_rounded(good, bad) is None
    assert fit_rounded(bad, bad) is None


def test_observations_must_be_on_the_grid():
    assert fit_rounded([1., 2., 3.], [1., 2.001, 3.]) is None
