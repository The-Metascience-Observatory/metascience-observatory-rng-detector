"""Ordered matching: fingerprint lookup (stage A), verification and block growth (stage B),
plus two exhaustive scans used when fingerprints cannot be used or a seed is already known."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .. import config
from ..index.lookup import StreamIndex
from ..sources.model import Sequence
from .affine import Fit, Z_MIN, fit_affine, sliding_fit_max_resid, tolerance
from . import evidence
from .evidence import ordered_bits, search_bits

WINDOW = 6            # points per sliding verification window
MAX_CANDIDATES = 60   # candidates verified per sequence (highest support first)
MIN_BLOCK = 6         # minimum non-clipped points for an accepted block
COARSE_FRACTION = 0.5 # below this fraction of usable fingerprint windows, use the correlation scan
SCAN_PREFIX = 200     # correlation scan aligns on at most this many leading points
SCAN_R_MIN = 0.95


@dataclass
class Block:
    obs_start: int            # inclusive index into the observed sequence
    obs_end: int              # exclusive
    stream_id: int
    offset: int               # stream position aligned with obs index 0 (point i <-> stream[offset+i]); may be < 0
    fit: Fit
    excess_bits: float = 0.0  # evidence beyond the search size (see evidence.py)
    clipped: list[int] = field(default_factory=list)   # observed indices sitting on a clip bound

    @property
    def n(self) -> int:
        return self.obs_end - self.obs_start

    @property
    def n_fit(self) -> int:
        return self.fit.n

    @property
    def stream_position(self) -> int:
        return self.offset + self.obs_start


def clip_mask(values: np.ndarray) -> np.ndarray:
    """Points sitting exactly on the sequence min or max.

    They are set aside during block growth (a clipped draw would otherwise break a block) and
    re-admitted afterwards, either as ordinary points if they fit or as clipped points if the
    prediction lies beyond the bound.
    """
    return (values == values.min()) | (values == values.max())


class _RunningFit:
    """Affine fit maintained with running sums so points can be appended in O(1)."""

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = 0.0

    def add(self, x: float, y: float) -> None:
        self.n += 1
        self.sx += x
        self.sy += y
        self.sxx += x * x
        self.sxy += x * y

    def params(self) -> tuple[float, float]:
        vx = self.sxx - self.sx * self.sx / self.n
        if vx <= 0:
            return self.sy / self.n, 0.0
        b = (self.sxy - self.sx * self.sy / self.n) / vx
        return self.sy / self.n - b * self.sx / self.n, b


def verify_candidate(values: np.ndarray, precision: float, stream: np.ndarray, offset: int,
                     stream_id: int, search: float, deadline: float | None = None) -> list[Block]:
    """Grow every block consistent with `stream` at `offset`; keep those whose evidence beats `search` bits.
    `deadline` (a `time.time()` value) returns the blocks found so far once passed: a long column whose
    blocks fit but fail the evidence test is regrown from every start, quadratic in its length."""
    n = len(values)
    L = len(stream)
    lo = max(0, -offset)
    hi = min(n, L - offset)
    if hi - lo < MIN_BLOCK:
        return []
    vr = float(np.ptp(values)) or 1.0
    tol = tolerance(precision, vr)
    clipped = clip_mask(values)
    keep = np.nonzero(~clipped[lo:hi])[0] + lo          # original indices of non-clipped points
    if len(keep) < MIN_BLOCK:
        return []
    obs_c = values[keep]
    s_c = stream[offset + keep]
    w = min(WINDOW, len(keep))
    mr = sliding_fit_max_resid(obs_c, s_c, w)
    good = mr <= tol
    if not good.any():
        return []
    blocks: list[Block] = []
    j = 0
    m = len(keep)
    while j <= m - w:
        if not good[j]:
            j += 1
            continue
        if deadline is not None and time.time() > deadline:
            break
        rf = _RunningFit()
        for t in range(j, j + w):
            rf.add(s_c[t], obs_c[t])
        k = j + w
        while k < m:
            a, b = rf.params()
            if abs(obs_c[k] - (a + b * s_c[k])) > tol:
                break
            rf.add(s_c[k], obs_c[k])
            k += 1
        # refine: with the whole block's fit, extend in both directions until stable. Needed
        # for coarse values, where a short seed fit extrapolates poorly.
        j0 = j
        for _ in range(50):
            f = fit_affine(obs_c[j:k], s_c[j:k])
            j2, k2 = j, k
            while j2 > 0 and abs(obs_c[j2 - 1] - (f.a + f.b * s_c[j2 - 1])) <= tol:
                j2 -= 1
            while k2 < m and abs(obs_c[k2] - (f.a + f.b * s_c[k2])) <= tol:
                k2 += 1
            if (j2, k2) == (j, k):
                break
            j, k = j2, k2
        idx = keep[j:k]
        fit = fit_affine(values[idx], stream[offset + idx])
        if fit.n >= MIN_BLOCK and fit.max_abs_resid <= tol and fit.fisher_z >= Z_MIN:
            start, end = int(idx[0]), int(idx[-1]) + 1
            ok_clip, regular = [], []
            lo_i = start - 1 if start > 0 and clipped[start - 1] else start
            hi_i = end + 1 if end < n and clipped[end] else end
            for i in range(lo_i, hi_i):
                if not clipped[i] or not (0 <= offset + i < L):
                    continue
                pred = fit.a + fit.b * stream[offset + i]
                v = values[i]
                if abs(v - pred) <= tol:
                    regular.append(int(i))
                elif (v == values.max() and pred >= v) or (v == values.min() and pred <= v):
                    ok_clip.append(int(i))
            if regular:                                   # extremes that fit are ordinary points
                idx = np.sort(np.concatenate([idx, np.array(regular, dtype=idx.dtype)]))
                fit = fit_affine(values[idx], stream[offset + idx])
                start, end = int(idx[0]), int(idx[-1]) + 1
            if ok_clip:
                start, end = min(start, min(ok_clip)), max(end, max(ok_clip) + 1)
            excess = ordered_bits(values[idx], tol, fit.n) - search
            if excess >= evidence.MARGIN_BITS:
                blocks.append(Block(start, end, stream_id, offset, fit, excess, ok_clip))
                j = max(k, j0 + 1)
                continue
        j = j0 + 1
    return blocks


def _dedupe(blocks: list[Block]) -> list[Block]:
    blocks = sorted(blocks, key=lambda b: (-b.n_fit, b.fit.max_abs_resid))
    kept: list[Block] = []
    for b in blocks:
        overlap = False
        for k in kept:
            inter = min(b.obs_end, k.obs_end) - max(b.obs_start, k.obs_start)
            if inter > 0 and inter >= 0.5 * b.n:
                overlap = True
                break
        if not overlap:
            kept.append(b)
    kept.sort(key=lambda b: b.obs_start)
    return kept


def _usable(seq: Sequence) -> bool:
    return len(seq.values) >= config.MIN_POINTS and seq.ordered and np.ptp(seq.values) > 0


def match_ordered(seq: Sequence, index: StreamIndex, restrict_streams: np.ndarray | None = None,
                  min_support: int | None = None, coarse_streams: np.ndarray | None = None,
                  backend=None) -> list[Block]:
    """Stage A + B. Coarse sequences (rounded values) also get a correlation scan over
    `coarse_streams` (default: the shortlist seeds)."""
    if not _usable(seq):
        return []
    values = seq.values
    n_streams = index.n_streams if restrict_streams is None else len(restrict_streams)
    search = search_bits(n_streams, index.raw_length, len(values))
    cands = index.query(values, seq.precision, min_support=min_support, restrict_streams=restrict_streams)
    blocks: list[Block] = []
    for c in cands[:MAX_CANDIDATES]:
        blocks.extend(verify_candidate(values, seq.precision, index.stream(c.stream_id), c.offset, c.stream_id, search))
    if index.usable_fraction(values, seq.precision) < COARSE_FRACTION:
        ids = coarse_streams
        if ids is None:
            ids = index.stream_ids_for_seeds(config.SHORTLIST_SEEDS)
        if restrict_streams is not None:
            ids = np.intersect1d(ids, restrict_streams)
        blocks.extend(scan_correlation(seq, index, ids, backend=backend))
    return _dedupe(blocks)


def scan_correlation(seq: Sequence, index: StreamIndex, stream_ids: np.ndarray, chunk: int = 256,
                     backend=None) -> list[Block]:
    """Correlate the leading points with every offset of each stream (whole-sequence alignment).

    Works for coarse values where 4-point fingerprints are meaningless: a 30-value column at two
    decimals still correlates at r ~ 0.999 with its true stream window and ~0 elsewhere.
    """
    if not _usable(seq):
        return []
    values = seq.values
    keep = ~clip_mask(values)
    m = min(len(values), SCAN_PREFIX)
    y = values[:m].copy()
    w = keep[:m].astype(np.float64)
    if w.sum() < config.MIN_POINTS:
        return []
    ym = (y * w).sum() / w.sum()
    yc = (y - ym) * w
    vy = float(yc @ yc)
    if vy <= 0:
        return []
    L = index.raw_length
    K = L - m + 1
    if K <= 0:
        return []
    search = search_bits(len(stream_ids), L, 1)
    # No block of this sequence can carry more evidence than a perfect fit of every point with the
    # largest spread a subset can have (sd <= range / 2). If that cannot beat the search, skip the scan.
    half = float(np.ptp(values)) / 2
    p_min = min(1.0, 2.0 * tolerance(seq.precision, 2 * half) / (half * math.sqrt(2 * math.pi)))
    if p_min > 0 and (len(values) - 2) * -math.log2(p_min) - search < evidence.MARGIN_BITS:
        return []
    nw = w.sum()
    cand: list[tuple[float, int, int]] = []
    if backend is not None:
        cand = backend.correlation_candidates(np.asarray(stream_ids), L, yc, w, SCAN_R_MIN, MAX_CANDIDATES)
        stream_ids = np.empty(0, dtype=np.int64)          # skip the CPU loop below
    for c0 in range(0, len(stream_ids), chunk):
        cid = np.asarray(stream_ids[c0:c0 + chunk])
        S = np.asarray(index.streams[cid])
        dots = np.zeros((len(cid), K))
        if w.all():
            # window sums from prefix sums; only the dot product needs the loop. NaN draws count as 0
            # here so they do not spread down the stream; `dots` is still NaN for the windows that
            # hold one, so those windows are never candidates.
            Z = np.nan_to_num(S)
            c1 = np.concatenate([np.zeros((len(cid), 1)), np.cumsum(Z, axis=1)], axis=1)
            c2 = np.concatenate([np.zeros((len(cid), 1)), np.cumsum(Z * Z, axis=1)], axis=1)
            s1 = c1[:, m:m + K] - c1[:, :K]
            s2 = c2[:, m:m + K] - c2[:, :K]
            for j in range(m):
                dots += yc[j] * S[:, j:j + K]
        else:
            s1 = np.zeros((len(cid), K))
            s2 = np.zeros((len(cid), K))
            for j in range(m):
                if w[j] == 0:
                    continue
                col = S[:, j:j + K]
                dots += yc[j] * col
                s1 += col
                s2 += col * col
        vx = s2 - s1 * s1 / nw
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.abs(dots) / np.sqrt(vx * vy)
        rows, cols = np.nonzero(r >= SCAN_R_MIN)
        for rr, cc in zip(rows, cols):
            cand.append((float(r[rr, cc]), int(cid[rr]), int(cc)))
    cand.sort(reverse=True)
    blocks: list[Block] = []
    for _, sid, off in cand[:MAX_CANDIDATES]:
        blocks.extend(verify_candidate(values, seq.precision, index.stream(sid), off, sid, search))
    return _dedupe(blocks)


def scan_streams(seq: Sequence, index: StreamIndex, stream_ids: np.ndarray, step: int | None = None,
                 backend=None, deadline: float | None = None) -> list[Block]:
    """Exhaustive sliding scan of a few streams (e.g. all streams of one seed) at every offset.

    Used once a seed is known from another sequence on the same page; it does not depend on
    the fingerprint index and so covers the whole raw stream length. `deadline` (a `time.time()`
    value) stops the scan early with the blocks found so far: one long column took hours
    (u040088, 2026-11-29). Callers compare the clock with it to know the scan was cut.
    """
    from numpy.lib.stride_tricks import sliding_window_view as swv
    if not _usable(seq):
        return []
    values = seq.values
    n = len(values)
    vr = float(np.ptp(values))
    tol = tolerance(seq.precision, vr)
    w = WINDOW
    clipped = clip_mask(values)
    if step is None:
        step = max(1, n // 50)       # any block of >= step + WINDOW points contains a start window
    starts = [i for i in range(0, n - w + 1, step) if not clipped[i:i + w].any()]
    search = search_bits(len(stream_ids), index.raw_length, n)
    blocks: list[Block] = []
    for sid in np.asarray(stream_ids):
        stream = index.stream(int(sid))
        X = swv(stream, w)                                   # (L-w+1, w)
        dx = X - X.mean(axis=1, keepdims=True)
        vx = (dx * dx).sum(axis=1)
        seen_offsets: set[int] = set()
        if deadline is not None and time.time() > deadline:
            break
        for i in starts:
            if deadline is not None and time.time() > deadline:
                break
            y = values[i:i + w]
            dy = y - y.mean()
            with np.errstate(divide="ignore", invalid="ignore"):
                b = (dx @ dy) / vx
            resid = dy[None, :] - b[:, None] * dx
            ok = np.nonzero(np.abs(resid).max(axis=1) <= tol)[0]
            if len(ok) > 200:          # coarse sequence: windows are not informative, rely on the correlation scan
                break
            for pos in ok:
                off = int(pos) - i
                if off < -n or off in seen_offsets:
                    continue
                seen_offsets.add(off)
                blocks.extend(verify_candidate(values, seq.precision, stream, off, int(sid), search, deadline))
    if deadline is None or time.time() <= deadline:
        blocks.extend(scan_correlation(seq, index, np.asarray(stream_ids), backend=backend))
    return _dedupe(blocks)
