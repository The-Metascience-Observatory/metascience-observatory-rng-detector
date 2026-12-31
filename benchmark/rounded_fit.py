"""CPU replay for the rounded-data benchmark. A compatible fit alone is not evidence."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def fit_rounded(z, y, decimals=2, cap=None) -> tuple[float, float] | None:
    """Find an intercept and positive slope reproducing all reported values.

    The model rounds a + b*z with NumPy, then optionally clips at a known
    upper cap on the same decimal grid. Both prefixes and full rows work.
    We maximize distance from rounding boundaries in tick units, then require
    exact float64 replay. A solution lying on a half-tick boundary can be
    missed because of ties-to-even or floating-point error.
    """
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if z.ndim != 1 or z.shape != y.shape or z.size < 2:
        return None
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        return None
    if not isinstance(decimals, (int, np.integer)) or not -308 <= decimals <= 308:
        return None
    decimals = int(decimals)
    if cap is not None and (not np.isfinite(cap) or np.round(cap, decimals) != cap or y.max() > cap):
        return None
    if not np.array_equal(np.round(y, decimals), y):
        return None

    # Positive slope makes the reported values monotone in z. Within each
    # plateau only the leftmost lower bound and rightmost upper bound matter.
    order = np.argsort(z)
    x, obs = z[order], y[order]
    if x[0] == x[-1] or obs[0] == obs[-1] or np.any(obs[1:] < obs[:-1]):
        return None
    ends = np.flatnonzero(obs[1:] != obs[:-1])
    if np.any(x[ends] == x[ends + 1]):
        return None
    lower = np.r_[0, ends + 1]
    upper = ends if cap is not None and obs[-1] == cap else np.r_[ends, len(x) - 1]

    # Scale z to [0, 1] and remove the baseline in integer tick units. For
    # each bound require sign * (intercept + slope*x - tick) + margin <= 0.5.
    scale = 10.0**decimals
    span = x[-1] - x[0]
    ticks = np.rint(obs * scale)
    if not np.isfinite(span) or not np.isfinite(ticks).all():
        return None
    i = np.r_[lower, upper]
    sign = np.r_[-np.ones(lower.size), np.ones(upper.size)]
    lhs = np.column_stack((sign, sign * ((x[i] - x[0]) / span), np.ones(i.size)))
    rhs = 0.5 + sign * (ticks[i] - ticks[0])
    fit = linprog(
        [0, 0, -1], A_ub=lhs, b_ub=rhs, bounds=[(None, None), (0, None), (0, 0.5)],
        method="highs", options={"primal_feasibility_tolerance": 1e-9},
    )
    if not fit.success:
        return None
    b = float(fit.x[1] / scale / span)
    a = float((fit.x[0] + ticks[0]) / scale - b * x[0])
    if b <= 0 or not np.isfinite([a, b]).all():
        return None
    replay = np.round(a + b * z, decimals)
    if cap is not None:
        replay = np.minimum(replay, cap)
    return (a, b) if np.array_equal(replay, y) else None
