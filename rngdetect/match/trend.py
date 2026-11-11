"""Trend plus noise: values that are a polynomial in a covariate plus seeded noise.

Typical synthetic data: ``x = np.linspace(0, 10, 50); y = 2*x + 1 + np.random.normal(0, 0.5, 50)``.
y is not an affine image of the draws, so the ordered matcher cannot see it. Here y is
modelled as ``y = B(x) c + s * w`` where B holds the polynomial basis 1, x, x^2, x^3 of the
covariate (the other axis of a scatter, or the row index of a column) and w is a window of
a stream. A cubic basis also covers lower-degree trends, so one scan per covariate suffices.

Search. Let Q be an orthonormal basis of B and r = y - Q Q^T y the de-trended values. For
the true window, r = s * (w - Q Q^T w), so the correlation

    rho(w) = r.w / (|r| * sqrt(|w|^2 - |Q^T w|^2))

is 1 (up to rounding), while for any other window it is ~N(0, 1/(n - p)). All the dot
products are sliding correlations of the stream with fixed kernels (r and the columns of
Q), so every offset of every stream is scored with a handful of convolutions (GPU) or
sliding sums (CPU). Candidates are then verified exactly by least squares on [B, w], with
the smallest polynomial degree that fits within the value precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import config
from ..index.lookup import StreamIndex
from ..sources.model import Sequence
from .affine import tolerance
from . import evidence
from .evidence import search_bits

MAX_DEGREE = 3
MIN_POINTS = 10           # need points beyond the 2 + MAX_DEGREE fitted parameters to carry evidence
PREFIX = 64               # leading points used to score windows (plenty: chance rho has sd ~ 1/sqrt(PREFIX - 5))
RHO_MIN = 0.98
MAX_CANDIDATES = 40
_SQRT2PI = math.sqrt(2 * math.pi)


@dataclass
class TrendHit:
    stream_id: int
    offset: int                  # stream position aligned with observed index 0
    degree: int                  # smallest polynomial degree that fits
    coef: list[float]            # trend coefficients in covariate units: c0 + c1 x + c2 x^2 + ...
    scale: float                 # noise coefficient s (signed) in value units per standard draw
    n: int
    max_abs_resid: float
    rel_resid: float
    rho: float
    excess_bits: float
    covariate: str               # 'x' | 'y' | 'index'
    fitted: np.ndarray = field(repr=False, default=None)
    noise_sd_ratio: float = 0.0  # |s| * sd(w) / sd(y): share of the spread that is noise


def _basis(x: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial basis of a standardised covariate (well conditioned), columns 1, t, t^2, ..."""
    sd = float(np.std(x)) or 1.0
    t = (x - float(np.mean(x))) / sd
    return np.vander(t, degree + 1, increasing=True)


def _orthonormal(B: np.ndarray) -> np.ndarray:
    Q, R = np.linalg.qr(B)
    keep = np.abs(np.diag(R)) > 1e-10 * max(1.0, float(np.abs(R).max()))
    return Q[:, keep]


def trend_bits(r_sd: float, tol: float, n: int, p: int) -> float:
    """As evidence.ordered_bits, against the spread of the de-trended values and with p fitted parameters."""
    if r_sd <= 0 or n <= p:
        return 0.0
    q = min(1.0, 2.0 * tol / (r_sd * _SQRT2PI))
    return (n - p) * -math.log2(q) if q > 0 else float("inf")


def covariates(seq: Sequence) -> list[tuple[str, np.ndarray]]:
    """Covariates to try: the paired axis when the adapter supplied one, else the row index."""
    n = len(seq.values)
    out = []
    if seq.covariate is not None and len(seq.covariate) == n and np.ptp(seq.covariate) > 0:
        out.append((seq.covariate_label or "paired", np.asarray(seq.covariate, dtype=np.float64)))
    else:
        out.append(("index", np.arange(n, dtype=np.float64)))
    return out


def _kernels(y: np.ndarray, x: np.ndarray, m: int):
    """De-trended prefix r, orthonormal basis Q (m x p), and the point mask (min/max excluded)."""
    yy, xx = y[:m], x[:m]
    keep = ~((yy == y.min()) | (yy == y.max()))
    if keep.sum() < MIN_POINTS:                 # e.g. two-level values: nothing to scan
        return np.zeros(m), np.zeros((m, 1)), np.zeros(m)
    Qk = _orthonormal(_basis(xx[keep], MAX_DEGREE))
    Q = np.zeros((m, Qk.shape[1]))
    Q[keep] = Qk
    yk = yy * keep
    r = yk - Q @ (Q.T @ yk)
    r[~keep] = 0.0
    return r, Q, keep.astype(np.float64)


def scan_candidates_cpu(index: StreamIndex, ids: np.ndarray, r: np.ndarray, Q: np.ndarray,
                        w: np.ndarray, rho_min: float, max_keep: int, chunk: int = 256):
    m = len(r)
    L = index.raw_length
    K = L - m + 1
    vr = float(r @ r)
    out = []
    for c0 in range(0, len(ids), chunk):
        cid = np.asarray(ids[c0:c0 + chunk])
        S = np.asarray(index.streams[cid])
        dot = np.zeros((len(cid), K))
        s2 = np.zeros((len(cid), K))
        proj = np.zeros((Q.shape[1], len(cid), K))
        for j in range(m):
            if w[j] == 0:
                continue
            col = S[:, j:j + K]
            dot += r[j] * col
            s2 += col * col
            for k in range(Q.shape[1]):
                proj[k] += Q[j, k] * col
        res = s2 - (proj * proj).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.abs(dot) / np.sqrt(np.maximum(res, 1e-300) * vr)
        rows, cols = np.nonzero(rho >= rho_min)
        out.extend((float(rho[a, b]), int(cid[a]), int(b)) for a, b in zip(rows, cols))
    out.sort(reverse=True)
    return out[:max_keep]


def verify_trend(y: np.ndarray, x: np.ndarray, precision: float, stream: np.ndarray, offset: int,
                 stream_id: int, search: float, covariate: str, rho: float = 0.0) -> TrendHit | None:
    n = len(y)
    if offset < 0 or offset + n > len(stream):
        return None
    w = stream[offset:offset + n]
    tol = tolerance(precision, float(np.ptp(y)) or 1.0)
    clipped = (y == y.min()) | (y == y.max())
    for degree in range(0, MAX_DEGREE + 1):
        B = _basis(x, degree)
        A = np.column_stack([B, w])
        for mask in (np.ones(n, bool), ~clipped):
            if mask.sum() < MIN_POINTS:
                continue
            sol, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
            resid = y[mask] - A[mask] @ sol
            mres = float(np.abs(resid).max())
            if mres > tol:
                continue
            p = degree + 2
            Qb = _orthonormal(B[mask])
            r = y[mask] - Qb @ (Qb.T @ y[mask])
            r_sd = float(np.sqrt(r @ r / max(mask.sum() - degree - 1, 1)))
            if r_sd <= 5 * tol:                 # values are (almost) exactly the trend: no noise to match
                return None
            excess = trend_bits(r_sd, tol, int(mask.sum()), p) - search
            if excess < evidence.MARGIN_BITS:
                return None
            # coefficients in covariate units: y = sum_k coef_k x^k + s w
            coef_raw = np.polyfit(x[mask], y[mask] - sol[-1] * w[mask], degree)[::-1] if degree else [float(sol[0])]
            s = float(sol[-1])
            return TrendHit(stream_id, offset, degree, [float(c) for c in coef_raw], s, int(mask.sum()), mres,
                            mres / (float(np.ptp(y)) or 1.0), rho, excess, covariate, A @ sol,
                            abs(s) * float(np.std(w)) / (float(np.std(y)) or 1.0))
    return None


def match_trend(seq: Sequence, index: StreamIndex, stream_ids: np.ndarray | None = None,
                backend=None) -> list[TrendHit]:
    """Trend-plus-noise matches of an ordered sequence against `stream_ids` (default: all)."""
    y = seq.values
    n = len(y)
    if n < MIN_POINTS or not seq.ordered or np.ptp(y) <= 0 or seq.role_hint == "jitter":
        return []
    ids = np.arange(index.n_streams) if stream_ids is None else np.asarray(stream_ids)
    L = index.raw_length
    hits: list[TrendHit] = []
    covs = covariates(seq)
    search = search_bits(len(ids), L, len(covs))
    for label, x in covs:
        m = min(n, PREFIX)
        r, Q, w = _kernels(y, x, m)
        if w.sum() < MIN_POINTS or float(r @ r) <= 0:
            continue
        if backend is not None:
            cand = backend.trend_candidates(ids, L, r, Q, w, RHO_MIN, MAX_CANDIDATES)
        else:
            cand = scan_candidates_cpu(index, ids, r, Q, w, RHO_MIN, MAX_CANDIDATES)
        for rho, sid, off in cand:
            h = verify_trend(y, x, seq.precision, index.stream(sid), off, sid, search, label, rho)
            if h is not None:
                hits.append(h)
    hits.sort(key=lambda h: -h.excess_bits)
    best: dict[tuple, TrendHit] = {}
    for h in hits:
        best.setdefault((h.stream_id, h.offset), h)
    return list(best.values())[:3]


def match_trend_many(seqs: list[Sequence], index: StreamIndex, stream_ids: np.ndarray | None = None,
                     backend=None) -> list[tuple[int, TrendHit]]:
    """match_trend over many sequences; on the GPU all of them share one batched scan."""
    ids = np.arange(index.n_streams) if stream_ids is None else np.asarray(stream_ids)
    if backend is None or not hasattr(backend, "trend_candidates_batch"):
        return [(i, h) for i, s in enumerate(seqs) for h in match_trend(s, index, ids)]
    L = index.raw_length
    items, meta = [], []
    for i, s in enumerate(seqs):
        y = s.values
        if len(y) < MIN_POINTS or not s.ordered or np.ptp(y) <= 0 or s.role_hint == "jitter":
            continue
        covs = covariates(s)
        for label, x in covs:
            r, Q, w = _kernels(y, x, min(len(y), PREFIX))
            if w.sum() < MIN_POINTS or float(r @ r) <= 0:
                continue
            items.append((r, Q, w))
            meta.append((i, label, x, search_bits(len(ids), L, len(covs))))
    if not items:
        return []
    cands = backend.trend_candidates_batch(ids, L, items, RHO_MIN, MAX_CANDIDATES)
    per_seq: dict[int, list[TrendHit]] = {}
    for (i, label, x, search), cand in zip(meta, cands):
        s = seqs[i]
        for rho, sid, off in cand:
            h = verify_trend(s.values, x, s.precision, index.stream(sid), off, sid, search, label, rho)
            if h is not None:
                per_seq.setdefault(i, []).append(h)
    out = []
    for i, hs in per_seq.items():
        hs.sort(key=lambda h: -h.excess_bits)
        best: dict[tuple, TrendHit] = {}
        for h in hs:
            best.setdefault((h.stream_id, h.offset), h)
        out += [(i, h) for h in list(best.values())[:3]]
    return out
