"""Check monotone candidates by replaying the original NumPy operations."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
try:
    from monotone_fit import fit_monotone
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("model", ["affine", "exp"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("decimals", [None, 0, 2, 6, 9])
def test_signed_strided_replay(model, sign, decimals):
    z = np.random.RandomState(912).randn(1200)[13::7]
    y = -0.41 + sign * 1.17 * z
    if model == "exp":
        y = np.exp(y)
    if decimals is not None:
        y = np.round(y, decimals)
    result = fit_monotone(z, y, decimals, sign, model)
    assert result is not None
    a, b = result
    assert sign * b > 0
    replay = a + b * z
    if model == "exp":
        replay = np.exp(replay)
    if decimals is None:
        np.testing.assert_allclose(replay, y, rtol=0., atol=np.ptp(y) * 1e-10)
    else:
        np.testing.assert_array_equal(np.round(replay, decimals), y)
    assert fit_monotone(z, y, decimals, -sign, model) is None
    bad = y.copy()
    bad[-1] = np.max(y) + 10
    assert fit_monotone(z, bad, decimals, sign, model) is None


def test_rounded_exp_zero_plateau():
    z = np.array([-50., -40., -15., -8., -4., -2., -1., 0., 1.])
    y = np.round(np.exp(-4. + 1.2 * z), 2)
    assert (y == 0).sum() >= 4
    a, b = fit_monotone(z, y, 2, model="exp")
    np.testing.assert_array_equal(np.round(np.exp(a + b*z), 2), y)
    assert fit_monotone(z, y, model="exp") is None
    assert fit_monotone(z, y - 0.01, 2, model="exp") is None
    assert fit_monotone(z, y + 0.001, 2, model="exp") is None


def test_excel_precision_checks_absolute_error_against_range():
    z = np.arange(100, dtype=float)
    y = 0.003 + z * 0.00001
    y[-1] += 1e-14
    assert fit_monotone(z, y) is not None
    y[-1] += 1e-12
    assert fit_monotone(z, y) is None


def test_reject_invalid_or_impossible_fits():
    x = np.arange(1., 5.)
    for bad in [x[1:], np.ones(4), x[None, :], np.r_[x[1:], np.nan], x * np.inf]:
        assert fit_monotone(x, bad) is None
        assert fit_monotone(bad, x) is None
    for kwargs in [{"model": "linear"}, {"sign": 0}, {"decimals": 1.5}, {"decimals": -1}]:
        assert fit_monotone(x, x, **kwargs) is None
    assert fit_monotone([1, 1, 2, 3], x, 2, model="exp") is None
    assert fit_monotone(x, [1, 2, 3, 100], 2, model="exp") is None
