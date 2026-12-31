"""Verify direct and exponentiated affine series, in either direction."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

if __package__:
    from .rounded_fit import fit_rounded
else:
    from rounded_fit import fit_rounded


def _places(values, decimals, significant):
    places = np.full(len(values), decimals, dtype=int)
    if significant is not None:
        mask = values > 0
        magnitude = np.floor(np.log10(values[mask])).astype(int)
        places[mask] = np.minimum(decimals, significant - 1 - magnitude)
    return places


def _round_exp(values, decimals, significant):
    places = _places(values, decimals, significant)
    out = np.empty_like(values)
    for d in np.unique(places):
        mask = places == d
        out[mask] = np.round(values[mask], int(d))
    return out


def _rounded_exp(x, y, decimals, significant):
    """Fit positive slope in log space, accounting for rounding in *output* space."""
    if np.any(y < 0) or not np.array_equal(_round_exp(y, decimals, significant), y):
        return None
    order = np.argsort(x)
    x, obs = x[order], y[order]
    if np.any(obs[1:] < obs[:-1]):
        return None
    ends = np.flatnonzero(obs[1:] != obs[:-1])
    if np.any(x[ends] == x[ends + 1]):
        return None
    # A constant plateau only needs constraints at its two endpoints. The
    # interval for a rounded zero extends down to minus infinity after log.
    first = np.r_[0, ends + 1]
    first = first[obs[first] > 0]
    last = np.r_[ends, len(obs) - 1]
    idx = np.r_[first, last]
    side = np.r_[-np.ones(len(first)), np.ones(len(last))]
    places = _places(obs, decimals, significant)
    peak = np.rint(obs[-1] * 10.0**int(places[-1]))
    if not np.isfinite(peak) or peak <= 0:
        return None
    # Center on a line through two positive plateaus. This keeps the solver
    # working with small residuals even for many digits after the decimal.
    # Scale the narrowest log interval to roughly unit width.
    span = x[-1] - x[0]
    j = first[0]
    b0 = np.log(obs[j] / obs[-1]) / (x[j] - x[-1]) if len(first) > 1 else 0.
    a0 = np.log(obs[-1]) - b0 * x[-1]
    log_pred = a0 + b0 * x[idx]
    pred = np.exp(log_pred)
    half_tick = 0.5 * np.power(10.0, -places[idx])
    residual = (obs[idx] - pred + side * half_tick) / pred
    # log1p preserves narrow intervals. Use the direct log difference when
    # the initial prediction is far off, including any underflow to zero.
    bounds = peak * np.where(np.abs(residual) < 0.5, np.log1p(residual),
                             np.log(obs[idx] + side * half_tick) - log_pred)
    lhs = np.column_stack((side, side * (x[idx] / span), np.ones(idx.size)))
    if not np.isfinite(bounds).all():
        return None
    # Ordering and the two distinct observations already enforce a
    # nonnegative slope. Both fitted corrections may have either sign.
    res = linprog([0., 0., -1.], A_ub=lhs, b_ub=side * bounds,
                  bounds=[(None, None), (None, None), (0., None)], method="highs",
                  options={"primal_feasibility_tolerance": 1e-9})
    if not res.success:
        return None
    b = float(b0 + res.x[1] / peak / span)
    a = float(a0 + res.x[0] / peak)
    return a, b


@np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore")
def fit_monotone(z, y, decimals=None, sign=1, model="affine", *,
                 significant=None) -> tuple[float, float] | None:
    """Return (a, signed b) for a+b*z or exp(a+b*z), or None on failure.

    Decimal observations must replay exactly after NumPy rounding. A solution
    on a rounding boundary can be missed. For full-precision spreadsheet
    values, allow at most 1e-10 of the observed range in absolute error.
    For rounded exponentials, significant can additionally limit the number
    of significant digits. Final replay uses the predicted magnitudes.
    """
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if z.ndim != 1 or z.shape != y.shape or z.size < 2:
        return None
    if sign not in (1, -1) or model not in ("affine", "exp"):
        return None
    if significant is not None and (
            model != "exp" or decimals is None or not isinstance(significant, int)
            or not 1 <= significant <= 15):
        return None
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        return None
    span = np.ptp(y)
    if not 0 < span < np.inf or not 0 < np.ptp(z) < np.inf:
        return None
    x = sign * z
    if decimals is None:
        if model == "exp" and np.any(y <= 0):
            return None
        target = np.log(y) if model == "exp" else y
        centered = x - x.mean()
        slope = np.dot(centered, target - target.mean()) / np.dot(centered, centered)
        intercept = target.mean() - slope * x.mean()
    else:
        if not isinstance(decimals, (int, np.integer)) or not 0 <= decimals <= 9:
            return None
        decimals = int(decimals)
        if model == "affine":
            pair = fit_rounded(x, y, decimals)
        else:
            pair = _rounded_exp(x, y, decimals, significant)
        if pair is None:
            return None
        intercept, slope = pair
    if not np.isfinite([intercept, slope]).all() or slope <= 0:
        return None
    a, b = float(intercept), float(sign * slope)
    replay = a + b * z
    if model == "exp":
        replay = np.exp(replay)
    if not np.isfinite(replay).all():
        return None
    if decimals is None:
        accepted = np.max(np.abs(replay - y)) <= 1e-10 * span
    elif significant is not None:
        accepted = np.array_equal(_round_exp(replay, decimals, significant), y)
    else:
        accepted = np.array_equal(np.round(replay, decimals), y)
    return (a, b) if accepted else None
