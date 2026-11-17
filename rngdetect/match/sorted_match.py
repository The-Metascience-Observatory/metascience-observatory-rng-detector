"""Stage C: order-free matching for shuffled or unordered data.

Sorted observed values are compared with sorted sliding windows of each stream. Sorting every
window is expensive, so windows are first screened by standardised skewness and kurtosis
(affine invariants computable for all windows at once from cumulative sums); only windows
whose moments agree with the observed cluster are sorted and fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config
from ..index.lookup import StreamIndex
from ..sources.model import Sequence
from .affine import Fit, Z_MIN, fit_affine, tolerance
from . import evidence
from .evidence import search_bits, sorted_bits

GAP_FACTOR = 4.0       # a gap > GAP_FACTOR * median gap splits sorted values into clusters
MAX_WINDOWS_SORTED = 200  # safety cap on windows sorted per stream chunk (CPU path)
MAX_WINDOWS_GPU = 4000     # cap on candidates proposed by the GPU per cluster, best moment agreement first


@dataclass
class SortedHit:
    cluster_indices: np.ndarray   # observed indices (in source order) of the matched cluster
    stream_id: int
    offset: int
    fit: Fit                      # fit of sorted observed vs sorted window
    excess_bits: float = 0.0

    @property
    def n(self) -> int:
        return int(len(self.cluster_indices))


def clusters_by_gap(values: np.ndarray, min_size: int = config.MIN_POINTS, max_cuts: int = 4) -> list[np.ndarray]:
    """Candidate clusters: the whole set plus every segment between two of the largest sorted gaps.

    A block of consecutive draws from one distribution forms one cluster of values; its
    boundary with another block is among the largest gaps, so segments between cut points
    always include the true cluster (unless blocks overlap in value, which is a miss).
    """
    order = np.argsort(values, kind="stable")
    sv = values[order]
    out = [order]
    N = len(sv)
    if N < min_size + 1:
        return out
    gaps = np.diff(sv)
    k = min(max_cuts, N - 1)
    cut_idx = np.sort(np.argsort(gaps)[-k:] + 1)            # positions where a new segment starts
    cuts = [0, *[int(c) for c in cut_idx if 0 < c < N], N]
    seen = {(0, N)}
    for i in range(len(cuts)):
        for j in range(i + 1, len(cuts)):
            a, b = cuts[i], cuts[j]
            if (a, b) in seen or b - a < min_size:
                continue
            seen.add((a, b))
            out.append(order[a:b])
    return out


def _standard_moments(x: np.ndarray) -> tuple[float, float]:
    d = x - x.mean()
    m2 = (d * d).mean()
    if m2 <= 0:
        return 0.0, 0.0
    return float((d ** 3).mean() / m2 ** 1.5), float((d ** 4).mean() / m2 ** 2)


_PREFIX_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
# Total streams x offsets cached per process, over ALL entries (5 float64 arrays per cell:
# ~320 MB). Until 2026-11-07 this capped each entry, not the total, and keyed entries by
# length too, so a worker could hold 64 entries (~20 GB) and a 10-worker run swapped the machine.
_PREFIX_CACHE_MAX_CELLS = 8_000_000


def _prefix_sums(S: np.ndarray) -> np.ndarray:
    """Cumulative sums of S, S^2, S^3, S^4 along each row, with a leading zero: shape (4, rows, L+1)."""
    P = np.zeros((4, S.shape[0], S.shape[1] + 1))
    if np.isnan(S).any():          # a NaN draw would spread to every later window of its stream
        S = np.nan_to_num(S)
    Sk = S.copy()
    for k in range(4):
        np.cumsum(Sk, axis=1, out=P[k, :, 1:])
        if k < 3:
            Sk *= S
    return P


def _streams_and_prefix(index: StreamIndex, cid: np.ndarray, L: int):
    """Stream rows and their prefix power sums, cached per process for small stream sets
    (the shortlist), since every cluster of every sequence scans the same streams."""
    key = (index.path.as_posix(), cid.tobytes())
    hit = _PREFIX_CACHE.get(key)
    if hit is not None and hit[0].shape[1] >= L:
        return hit[0][:, :L], hit[1][:, :, :L + 1]          # prefix sums of a prefix are a prefix
    S = np.asarray(index.streams[cid, :L])
    P = _prefix_sums(S)
    if S.size <= _PREFIX_CACHE_MAX_CELLS:
        _PREFIX_CACHE.pop(key, None)
        while _PREFIX_CACHE and S.size + sum(s.size for s, _ in _PREFIX_CACHE.values()) > _PREFIX_CACHE_MAX_CELLS:
            _PREFIX_CACHE.pop(next(iter(_PREFIX_CACHE)))      # evict oldest
        _PREFIX_CACHE[key] = (S, P)
    return S, P


def _window_moments(P: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Skewness and kurtosis of every length-n window, from prefix power sums."""
    s1, s2, s3, s4 = ((P[k, :, n:] - P[k, :, :-n]) / n for k in range(4))
    m2 = s2 - s1 ** 2
    m3 = s3 - 3 * s1 * s2 + 2 * s1 ** 3
    m4 = s4 - 4 * s1 * s3 + 6 * s1 ** 2 * s2 - 3 * s1 ** 4
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = m3 / m2 ** 1.5
        g2 = m4 / m2 ** 2
    return g1, g2


def _candidate_windows(P: np.ndarray, n: int, g1o: float, g2o: float, tol_g: float):
    """(rows, cols, |g1| error) of windows whose skewness and kurtosis match the observed cluster.

    Skewness is screened on every window with in-place arithmetic; kurtosis only on the few
    survivors. |skewness| is compared because the axis may be flipped.
    """
    inv = 1.0 / n
    s1 = P[0, :, n:] - P[0, :, :-n]
    s1 *= inv
    s2 = P[1, :, n:] - P[1, :, :-n]
    s2 *= inv
    m3 = P[2, :, n:] - P[2, :, :-n]
    m3 *= inv                                  # s3
    t = s1 * s2
    t *= 3.0
    m3 -= t                                    # s3 - 3 s1 s2
    np.multiply(s1, s1, out=t)                 # s1^2
    m2 = s2 - t                                # s2 - s1^2
    t *= s1
    t *= 2.0
    m3 += t                                    # + 2 s1^3
    with np.errstate(divide="ignore", invalid="ignore"):
        np.power(m2, 1.5, out=t)
        np.divide(m3, t, out=m3)               # g1
        np.abs(m3, out=m3)
        m3 -= abs(g1o)
        np.abs(m3, out=m3)
    rows, cols = np.nonzero(m3 <= tol_g)
    if len(rows) == 0:
        return rows, cols, m3[rows, cols]
    a1 = s1[rows, cols]
    a2 = s2[rows, cols]
    a3 = (P[2, rows, cols + n] - P[2, rows, cols]) * inv
    a4 = (P[3, rows, cols + n] - P[3, rows, cols]) * inv
    mm2 = a2 - a1 ** 2
    mm4 = a4 - 4 * a1 * a3 + 6 * a1 ** 2 * a2 - 3 * a1 ** 4
    with np.errstate(divide="ignore", invalid="ignore"):
        g2 = mm4 / mm2 ** 2
    keep = np.abs(g2 - g2o) <= 3 * tol_g
    return rows[keep], cols[keep], m3[rows[keep], cols[keep]]


def _sliding_moments(S: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Skewness and kurtosis of every length-n window of each row of S, shape (rows, L-n+1)."""
    return _window_moments(_prefix_sums(S), n)


def _batch_fit(o: np.ndarray, W: np.ndarray):
    """Affine fit of sorted observed o (n,) against each row of W (m, n): returns b, a, r, max|resid|."""
    om = o.mean()
    oc = o - om
    wm = W.mean(axis=1, keepdims=True)
    dx = W - wm
    vx = (dx * dx).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (dx @ oc) / vx
        resid = oc[None, :] - b[:, None] * dx
        vy = float(oc @ oc)
        r = np.abs(dx @ oc) / np.sqrt(vx * vy)
    a = om - b * wm[:, 0]
    return b, a, r, np.abs(resid).max(axis=1)


def match_sorted(seq: Sequence, index: StreamIndex, stream_ids: np.ndarray | None = None,
                 max_offset: int | None = None, rel_resid: float = 1e-4,
                 chunk: int = 128, backend=None) -> list[SortedHit]:
    """Order-free matching. `backend` (match.gpu.GpuBackend) proposes candidate windows on the
    GPU; candidates are verified exactly on the CPU either way."""
    values = seq.values
    if len(values) < config.MIN_POINTS or np.ptp(values) <= 0:
        return []
    ids = np.arange(index.n_streams) if stream_ids is None else np.asarray(stream_ids)
    L = index.raw_length if max_offset is None else min(index.raw_length, max_offset)
    hits: list[SortedHit] = []
    clusters = clusters_by_gap(values)
    search = search_bits(len(ids), L, 2 * len(clusters))
    chunks = [np.asarray(ids[c0:c0 + chunk]) for c0 in range(0, len(ids), chunk)]
    for cl in clusters:
        o = np.sort(values[cl])
        n = len(o)
        vr = float(np.ptp(o))
        if n < config.MIN_POINTS or vr <= 0 or n > L:
            continue
        g1o, g2o = _standard_moments(o)
        tol_g = 1e-3 + 10.0 * seq.precision / vr
        tol = tolerance(seq.precision, vr, rel_resid)
        bits = sorted_bits(o, tol)
        if bits - search < evidence.MARGIN_BITS:          # cannot reach the evidence bar even if perfect
            continue
        # 1. propose (stream id, offset) candidates
        if backend is not None:
            cand_sid, cand_col = backend.candidate_windows(ids, L, n, g1o, g2o, tol_g,
                                                           min(MAX_WINDOWS_GPU, MAX_WINDOWS_SORTED * max(1, len(chunks))))
            if len(cand_sid) == 0:
                continue
            W = np.stack([np.asarray(index.streams[sid, c:c + n]) for sid, c in zip(cand_sid, cand_col)])
        else:
            sid_parts, col_parts, w_parts = [], [], []
            for cid in chunks:
                S, P = _streams_and_prefix(index, cid, L)
                rows, cols, err = _candidate_windows(P, n, g1o, g2o, tol_g)
                if len(rows) == 0:
                    continue
                if len(rows) > MAX_WINDOWS_SORTED:
                    sel = np.argsort(err)[:MAX_WINDOWS_SORTED]
                    rows, cols = rows[sel], cols[sel]
                sid_parts.append(cid[rows])
                col_parts.append(cols)
                w_parts.append(S[rows[:, None], cols[:, None] + np.arange(n)[None, :]])
            if not sid_parts:
                continue
            cand_sid, cand_col, W = np.concatenate(sid_parts), np.concatenate(col_parts), np.concatenate(w_parts)
        # 2. exact verification, float64
        W = np.sort(W, axis=1)
        for Wc in (W, W[:, ::-1]):                # a negative slope reverses the order statistics
            _, _, r, mres = _batch_fit(o, Wc)
            with np.errstate(invalid="ignore"):
                z = np.arctanh(np.minimum(r, 1 - 1e-16)) * np.sqrt(max(n - 3, 1))
            good = np.nonzero((mres <= tol) & (z >= Z_MIN))[0]
            for j in good:
                fit = fit_affine(o, Wc[j])
                hits.append(SortedHit(cl, int(cand_sid[j]), int(cand_col[j]), fit, bits - search))
    # keep the best hit per cluster
    best: dict[tuple, SortedHit] = {}
    for h in hits:
        key = (h.n, int(h.cluster_indices[0]))
        if key not in best or h.fit.max_abs_resid < best[key].fit.max_abs_resid:
            best[key] = h
    return sorted(best.values(), key=lambda h: -h.n)
