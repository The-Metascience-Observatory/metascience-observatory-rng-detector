"""Affine-invariant fingerprints of 4 consecutive values.

For a window (v0, v1, v2, v3) the ratios t1 = (v1-v0)/(v3-v0) and t2 = (v2-v0)/(v3-v0) are
unchanged by any map v -> a + b*v (b may be negative, so axis flips are fine). Quantised to
BUCKET they become an int64 key. The same code runs on index streams and on observed
sequences, so the two sides agree bucket for bucket.
"""

from __future__ import annotations

import numpy as np

from ..config import BUCKET, MIN_SPAN_FRACTION

_OFF = 1 << 20          # bucket offset so keys stay positive
_SHIFT = 21             # bits per dimension
MAX_ABS_T = 50.0        # windows with wilder ratios are skipped (span is tiny relative to neighbours)

# Interquartile range of the standard distributions, used for the index-side span threshold.
STANDARD_IQR = {"normal": 1.3489795, "uniform": 0.5}


def pack(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    return ((b1.astype(np.int64) + _OFF) << _SHIFT) | (b2.astype(np.int64) + _OFF)


def invariants(values: np.ndarray, min_span: float):
    """Return (t1, t2, window_index, span) for every valid 4-window of `values`."""
    v = np.asarray(values, dtype=np.float64)
    if v.shape[-1] < 4:
        empty = np.empty(0)
        return empty, empty, np.empty(0, dtype=np.int64), empty
    v0, v1, v2, v3 = v[..., :-3], v[..., 1:-2], v[..., 2:-1], v[..., 3:]
    d = v3 - v0
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (v1 - v0) / d
        t2 = (v2 - v0) / d
    ok = (np.abs(d) >= min_span) & np.isfinite(t1) & np.isfinite(t2) \
        & (np.abs(t1) <= MAX_ABS_T) & (np.abs(t2) <= MAX_ABS_T)
    idx = np.nonzero(ok)
    window_index = idx[-1]
    return t1[idx], t2[idx], window_index, d[idx]


def buckets(t: np.ndarray) -> np.ndarray:
    return np.floor(t / BUCKET).astype(np.int64)


def observed_min_span(values: np.ndarray) -> float:
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    if iqr <= 0:
        iqr = np.ptp(values) / 2 if np.ptp(values) > 0 else 1.0
    return MIN_SPAN_FRACTION * iqr


def tolerance_buckets(precision: float, span: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """How many neighbouring buckets each window may be off by, given absolute value precision."""
    tmax = np.maximum(np.abs(t1), np.abs(t2))
    err = 2.0 * precision * (1.0 + tmax) / np.abs(span)
    return np.ceil(err / BUCKET).astype(np.int64)
