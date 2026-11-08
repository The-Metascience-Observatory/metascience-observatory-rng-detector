"""Least-squares affine fit obs ~ a + b * stream, and the acceptance rule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z_MIN = 10.0                 # Fisher z = atanh(r) * sqrt(n - 3) must exceed this
REL_RESID_MAX = 1e-4         # ... and max |residual| must be below this fraction of the observed range
PRECISION_MULT = 1.5         # ... or below this multiple of the stated value precision (max abs error)


@dataclass
class Fit:
    a: float
    b: float
    r: float
    fisher_z: float
    max_abs_resid: float
    rms_resid: float
    n: int
    resid: np.ndarray


def fit_affine(obs: np.ndarray, s: np.ndarray) -> Fit:
    obs = np.asarray(obs, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    n = len(obs)
    xm, ym = s.mean(), obs.mean()
    sx = s - xm
    sy = obs - ym
    vx = float(sx @ sx)
    if vx <= 0 or n < 3:
        return Fit(float(ym), 0.0, 0.0, 0.0, float(np.abs(sy).max() if n else 0.0), 0.0, n, sy)
    b = float(sx @ sy) / vx
    a = float(ym - b * xm)
    resid = obs - (a + b * s)
    vy = float(sy @ sy)
    r = float(abs(sx @ sy) / np.sqrt(vx * vy)) if vy > 0 else 0.0
    r = min(r, 1.0 - 1e-16)
    z = float(np.arctanh(r) * np.sqrt(max(n - 3, 1)))
    return Fit(a, b, r, z, float(np.abs(resid).max()), float(np.sqrt(resid @ resid / n)), n, resid)


def tolerance(precision: float, value_range: float, rel: float = REL_RESID_MAX) -> float:
    return max(PRECISION_MULT * precision, rel * value_range)


def accept(fit: Fit, precision: float, value_range: float, rel: float = REL_RESID_MAX,
           z_min: float = Z_MIN) -> bool:
    return fit.n >= 3 and fit.fisher_z >= z_min and fit.max_abs_resid <= tolerance(precision, value_range, rel)


def sliding_fit_max_resid(obs: np.ndarray, s: np.ndarray, w: int) -> np.ndarray:
    """For every window of `w` consecutive points, max |residual| of its own affine fit."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    if len(obs) < w:
        return np.empty(0)
    X = swv(s, w)
    Y = swv(obs, w)
    xm = X.mean(axis=1, keepdims=True)
    ym = Y.mean(axis=1, keepdims=True)
    dx = X - xm
    dy = Y - ym
    vx = (dx * dx).sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (dx * dy).sum(axis=1, keepdims=True) / vx
    b = np.where(np.isfinite(b), b, 0.0)
    resid = dy - b * dx
    return np.abs(resid).max(axis=1)
