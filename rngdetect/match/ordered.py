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
SCAN_WINDOW = 32      # points per sliding window of the correlation scan (blocks that start mid-column)
SCAN_WINDOW_MIN = 12  # ... narrowed to this where the values are precise enough for a short block to pass
SCAN_MAX_WINDOWS = 24 # sliding windows per sequence; their stride grows on longer columns
RUN_MIN = 20          # shortest run of coarser values that is matched on its own (mixed-precision columns);
                      # a run holding at least half the column may be as short as config.MIN_POINTS
RUN_MAX = 8           # such runs matched per sequence, longest first
_FFT_CACHE_STREAMS = 1024   # stream sets up to this size keep their transform between sequences
_FFT_CACHE: dict = {}


@dataclass
class Block:
    obs_start: int            # inclusive index into the observed sequence
    obs_end: int              # exclusive
    stream_id: int
    offset: int               # stream position aligned with obs index 0 (point i <-> stream[offset+i]); may be < 0
    fit: Fit
    excess_bits: float = 0.0  # evidence beyond the search size (see evidence.py)
    clipped: list[int] = field(default_factory=list)   # observed indices sitting on a clip bound
    precision: float | None = None   # rounding scale the block was matched at, when coarser than the sequence's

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


def charge(seq: Sequence, blocks: list[Block]) -> list[Block]:
    """Blocks of a sequence that is itself one of several tries on the same cells (a difference or ratio of
    two columns): each pays the sequence's `extra_search_bits`, and those then under the margin go."""
    extra = float((seq.provenance.extra or {}).get("extra_search_bits") or 0.0)
    if extra <= 0:
        return blocks
    for b in blocks:
        b.excess_bits -= extra
    return [b for b in blocks if b.excess_bits >= evidence.MARGIN_BITS]


def _usable(seq: Sequence) -> bool:
    return len(seq.values) >= config.MIN_POINTS and seq.ordered and np.ptp(seq.values) > 0


def coarse_runs(values: np.ndarray, precision: float) -> list[tuple[int, int, float]]:
    """(start, end, precision) of runs of consecutive values written with fewer decimals than the
    sequence as a whole, longest first.

    A column that stacks measured values (three decimals) on generated ones (whole numbers) gets
    the precision of its finest cells, and at that tolerance the rounded block can never fit. Each
    such run of at least RUN_MIN values is matched on its own at its own precision, and so is a shorter
    one that makes up at least half the column (a few =AVERAGE or =STDEV cells under it). Only for
    decimal precisions (0.5 * 10^-D, as tabular sources report); marker coordinates have none.
    """
    if not precision > 0:
        return []
    D = -math.log10(2 * precision)
    if abs(D - round(D)) > 1e-6 or not 1 <= round(D) <= 10:
        return []
    D = int(round(D))
    n = len(values)
    dec = np.full(n, D, dtype=np.int64)
    for d in range(D - 1, -1, -1):
        dec[np.abs(np.round(values, d) - values) < 1e-9] = d
    runs: dict[tuple[int, int], float] = {}
    for d in sorted(set(dec.tolist())):
        if d >= D:
            break
        ok = np.concatenate([[False], dec <= d, [False]])
        edges = np.flatnonzero(ok[1:] != ok[:-1])
        for p, q in zip(edges[::2], edges[1::2]):
            if (q - p >= RUN_MIN or (q - p >= config.MIN_POINTS and 2 * (q - p) >= n)) and q - p < n:
                runs.setdefault((int(p), int(q)), 0.5 * 10.0 ** (-d))      # coarsest level first
    out = sorted(((p, q, pr) for (p, q), pr in runs.items()), key=lambda t: t[0] - t[1])
    return out[:RUN_MAX]


def shift_block(b: Block, p: int, precision: float | None, excess_bits: float | None = None) -> Block:
    """A block found in the run starting at index `p` of a sequence, in that sequence's indices."""
    return Block(b.obs_start + p, b.obs_end + p, b.stream_id, b.offset - p, b.fit,
                 b.excess_bits if excess_bits is None else excess_bits, [c + p for c in b.clipped], precision)


def match_ordered(seq: Sequence, index: StreamIndex, restrict_streams: np.ndarray | None = None,
                  min_support: int | None = None, coarse_streams: np.ndarray | None = None,
                  backend=None) -> list[Block]:
    """Stage A + B. Coarse sequences (rounded values) also get a correlation scan over
    `coarse_streams` (default: the shortlist seeds). Runs of values coarser than the rest of the
    sequence (see `coarse_runs`) are then matched on their own; their blocks come back in this
    sequence's indices, with the evidence reduced for the choice of run."""
    if not _usable(seq):
        return []
    blocks = _match_whole(seq, index, restrict_streams, min_support, coarse_streams, backend)
    n = len(seq.values)
    for p, q, prec in coarse_runs(seq.values, seq.precision):
        sub = Sequence(seq.values[p:q], True, seq.provenance, prec, seq.role_hint)
        for b in _match_whole(sub, index, restrict_streams, min_support, coarse_streams, backend):
            excess = b.excess_bits - math.log2(n / (q - p))
            if excess >= evidence.MARGIN_BITS:
                blocks.append(shift_block(b, p, prec, excess))
    return _dedupe(blocks)


def _match_whole(seq: Sequence, index: StreamIndex, restrict_streams: np.ndarray | None,
                 min_support: int | None, coarse_streams: np.ndarray | None, backend) -> list[Block]:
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


def scan_width(values: np.ndarray, precision: float, need_bits: float) -> int:
    """Points per sliding window: the length of the shortest block that could carry `need_bits` (search
    size plus margin) at this precision, between SCAN_WINDOW_MIN and SCAN_WINDOW. Coarse values need
    the full window; at three or more digits a 13-cell block can pass, and a 32-point window over it
    would hold mostly other values."""
    per_point = ordered_bits(values, tolerance(precision, float(np.ptp(values)) or 1.0), 3)
    if per_point <= 0:
        return SCAN_WINDOW
    return int(min(SCAN_WINDOW, max(SCAN_WINDOW_MIN, math.ceil(2 + need_bits / per_point))))


def scan_windows(n: int, width: int = SCAN_WINDOW) -> list[tuple[int, int]]:
    """(start, length) of the stretches the correlation scan aligns: the leading SCAN_PREFIX points,
    then windows of `width` points every half window (further apart on columns too long for
    SCAN_MAX_WINDOWS of them), the last one ending at the last value. A block of at least one window
    plus one stride holds a whole window."""
    out = [(0, min(n, SCAN_PREFIX))]
    W = width
    if n >= W + W // 4:
        stride = max(W // 2, -(-(n - W) // (SCAN_MAX_WINDOWS - 1)))
        starts = list(range(0, n - W + 1, stride))
        if starts[-1] != n - W:
            starts.append(n - W)
        out.extend((p, W) for p in starts)
    return out


def _stream_transforms(index: StreamIndex, cid: np.ndarray, L: int):
    """Streams with NaN draws set to 0, their single-precision real FFT, and the NaN mask (None
    without NaNs). Single precision is enough to propose candidates; each is verified exactly."""
    from scipy import fft as sfft
    key = (index.path.as_posix(), L, cid.tobytes()) if len(cid) <= _FFT_CACHE_STREAMS else None
    S = np.asarray(index.streams[cid, :L], dtype=np.float64)
    nan = np.isnan(S)
    has_nan = bool(nan.any())
    Z = np.nan_to_num(S) if has_nan else S
    FZ = _FFT_CACHE.get(key) if key is not None else None
    if FZ is None:
        FZ = sfft.rfft(Z.astype(np.float32), axis=1)
        if key is not None:
            _FFT_CACHE.clear()                  # one stream set at a time: ~60 MB for the shortlist
            _FFT_CACHE[key] = FZ
    return Z, FZ, (nan if has_nan else None)


def _correlation_candidates(index: StreamIndex, stream_ids: np.ndarray, L: int,
                            kernels: list[tuple[int, np.ndarray, np.ndarray]], chunk: int,
                            rows: int = 64) -> list[tuple[float, int, int]]:
    """(r, stream id, offset of obs index 0) where a kernel correlates with a stream window at
    r >= SCAN_R_MIN. Each kernel is (start in the sequence, centred weighted values, 0/1 weights).
    Sliding dot products come from one FFT per kernel: circular correlation of length L is exact
    for the L - m + 1 windows that do not wrap. Streams are taken `rows` at a time so the work
    arrays stay in the processor cache."""
    from scipy import fft as sfft
    cand: list[tuple[float, int, int]] = []
    ids = np.asarray(stream_ids)
    if len(ids) <= _FFT_CACHE_STREAMS:
        chunk = max(chunk, len(ids))
    r2 = SCAN_R_MIN * SCAN_R_MIN
    prepared = []
    for start, yc, w in kernels:
        m = len(yc)
        if L - m + 1 <= 0:
            continue
        uniform = bool(w.all())
        Fy = np.conj(sfft.rfft(yc.astype(np.float32), n=L))
        Fw = None if uniform else np.conj(sfft.rfft(w.astype(np.float32), n=L))
        prepared.append((start, m, float(yc @ yc), float(w.sum()), Fy, Fw))
    need_sq = any(k[5] is not None for k in prepared)
    for c0 in range(0, len(ids), chunk):
        cid = ids[c0:c0 + chunk]
        Zc, FZc, nanc = _stream_transforms(index, cid, L)
        for r0 in range(0, len(cid), rows):
            Z, FZ = Zc[r0:r0 + rows], FZc[r0:r0 + rows]
            nan = nanc[r0:r0 + rows] if nanc is not None and nanc[r0:r0 + rows].any() else None
            zero = np.zeros((len(Z), 1))
            c1 = np.concatenate([zero, np.cumsum(Z, axis=1)], axis=1)
            c2 = np.concatenate([zero, np.cumsum(Z * Z, axis=1)], axis=1)
            cn = np.concatenate([zero, np.cumsum(nan, axis=1)], axis=1) if nan is not None else None
            FZ2 = sfft.rfft((Z * Z).astype(np.float32), axis=1) if need_sq else None
            Fn = sfft.rfft(nan.astype(np.float32), axis=1) if need_sq and nan is not None else None
            for start, m, vy, nw, Fy, Fw in prepared:
                K = L - m + 1
                dots = sfft.irfft(FZ * Fy, n=L, axis=1)[:, :K].astype(np.float64)
                if Fw is None:
                    s1 = c1[:, m:m + K] - c1[:, :K]
                    s2 = c2[:, m:m + K] - c2[:, :K]
                    bad = (cn[:, m:m + K] - cn[:, :K]) > 0 if cn is not None else None
                else:                           # points on a clip bound carry no weight
                    s1 = sfft.irfft(FZ * Fw, n=L, axis=1)[:, :K].astype(np.float64)
                    s2 = sfft.irfft(FZ2 * Fw, n=L, axis=1)[:, :K].astype(np.float64)
                    bad = sfft.irfft(Fn * Fw, n=L, axis=1)[:, :K] > 0.5 if Fn is not None else None
                vx = s2 - s1 * s1 / nw
                hit = (vx > 0) & (dots * dots >= (r2 * vy) * vx)
                if bad is not None:
                    hit &= ~bad                 # a window holding a NaN draw is never a candidate
                for rr, cc in zip(*np.nonzero(hit)):
                    r = abs(float(dots[rr, cc])) / math.sqrt(float(vx[rr, cc]) * vy)
                    cand.append((r, int(cid[r0 + rr]), int(cc) - start))
    return cand


def scan_correlation(seq: Sequence, index: StreamIndex, stream_ids: np.ndarray, chunk: int = 256,
                     backend=None) -> list[Block]:
    """Correlate stretches of the sequence with every offset of each stream.

    Works for coarse values where 4-point fingerprints are meaningless: a 30-value column at two
    decimals still correlates at r ~ 0.999 with its true stream window and ~0 elsewhere. The
    stretches are the leading points (a column that is one stream from its first value) and
    sliding windows (`scan_windows`), which find a block that starts further down the column,
    e.g. generated rows stacked under measured ones.
    """
    if not _usable(seq):
        return []
    values = seq.values
    n = len(values)
    keep = ~clip_mask(values)
    L = index.raw_length
    kernels: list[tuple[int, np.ndarray, np.ndarray]] = []
    width = scan_width(values, seq.precision, search_bits(len(stream_ids), L, 1) + evidence.MARGIN_BITS)
    for start, m in scan_windows(n, width):
        y = values[start:start + m]
        w = keep[start:start + m].astype(np.float64)
        if w.sum() < config.MIN_POINTS or m > L:
            continue
        yc = (y - (y * w).sum() / w.sum()) * w
        if float(yc @ yc) > 0:
            kernels.append((start, yc, w))
    if not kernels:
        return []
    search = search_bits(len(stream_ids), L, len(kernels))
    # No block of this sequence can carry more evidence than a perfect fit of every point with the
    # largest spread a subset can have (sd <= range / 2). If that cannot beat the search, skip the scan.
    half = float(np.ptp(values)) / 2
    p_min = min(1.0, 2.0 * tolerance(seq.precision, 2 * half) / (half * math.sqrt(2 * math.pi)))
    if p_min > 0 and (len(values) - 2) * -math.log2(p_min) - search < evidence.MARGIN_BITS:
        return []
    cand: list[tuple[float, int, int]] = []
    if backend is not None:
        for start, yc, w in kernels:
            cand.extend((r, sid, pos - start) for r, sid, pos in
                        backend.correlation_candidates(np.asarray(stream_ids), L, yc, w, SCAN_R_MIN, MAX_CANDIDATES))
    else:
        cand = _correlation_candidates(index, stream_ids, L, kernels, chunk)
    best: dict[tuple[int, int], float] = {}
    for r, sid, off in cand:                    # one alignment is often seen by several windows
        if r > best.get((sid, off), 0.0):
            best[(sid, off)] = r
    blocks: list[Block] = []
    for (sid, off), _ in sorted(best.items(), key=lambda kv: -kv[1])[:MAX_CANDIDATES]:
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
