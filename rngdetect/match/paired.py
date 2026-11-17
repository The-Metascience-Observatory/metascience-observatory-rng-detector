"""Paired 2D matching for scatter points whose drawing order is lost (raster images, shuffled
vector output), tolerant of missed and spurious markers.

A scatter made as ``x = rng.normal(mx, sx, n); y = rng.normal(my, sy, n)`` puts point i at
(ax + bx * w[s + i], ay + by * w[s + n + i]) for one stream window w. Even without drawing
order, the *pairing* of x and y carries the evidence: a predicted point landing on an observed
marker by chance is rare (probability ~ marker density x tolerance area), so dozens of hits
are overwhelming, while a few missed, merged or spurious detections cost little. The 1D
order-free matcher, by contrast, needs every value of the window and fails on such images.

Layouts tried: 'xy' (x block then y block), 'yx', 'zip' (x0, y0, x1, y1, ...) and 'zip_yx'.
The point count n is unknown when markers overlap, so a range around the detected count is
scanned; each sign of each slope is tried (image y axes point down).

Search. For each candidate (stream, offset s, n, layout, signs) the affine maps are fitted
from the observed and window means and SDs, and the share of predicted points falling inside
a dilated occupancy grid of the observed points is scored. Dense on the GPU (unfolded windows,
one gather per candidate point), numpy on the CPU. Offsets are limited to the first
``max_offset`` draws (default 2,048; `screen` passes 256 on the CPU).

Verification. Top candidates are refined in float64: mutual-nearest assignment of predicted to
observed points within a shrinking radius, then least squares per axis, three rounds. A point
counts as matched when it lies within ``tol`` of its predicted position.

Evidence. Under the null a predicted point lands within tol of some observed point with
probability p0, the larger of n_obs * pi * tol^2 / area (uniform density over the observed
bounding box) and the share matched when the same refit is run with the x-y pairing scrambled
(which accounts for clustered markers and for the fitted parameters). The evidence is the
binomial tail -log2 P(K >= k | n, p0), less log2(search size) and the four fitted parameters
(log2(range / tol) bits each). A match must also explain at least half of min(points drawn,
markers detected): a generated scatter accounts for most of its markers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..index.lookup import StreamIndex
from . import evidence

MIN_POINTS = 15
MAX_OFFSET = 2048
GRID = 512
COARSE_RADIUS = 0.02          # dilation of the occupancy grid, as a share of each axis range
MIN_SCORE = 0.5               # share of predicted points on observed ink to keep a candidate
MAX_CANDIDATES = 60
MIN_MATCH_SHARE = 0.5      # matched points / min(points drawn, markers detected)
NULL_PERMUTATIONS = 4      # scrambled-pairing refits that set the empirical chance rate
SCORE_POINTS = 20         # leading points of each candidate scored in the coarse scan
LAYOUTS = ("xy", "yx", "zip", "zip_yx")
SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass
class PairedHit:
    stream_id: int
    offset: int
    n: int                       # points the generator drew
    layout: str
    k: int                       # matched points
    ax: float
    bx: float
    ay: float
    by: float
    tol: float
    rms: float
    max_resid: float
    p0: float
    excess_bits: float
    score: float = 0.0
    obs_idx: np.ndarray = field(default=None, repr=False)     # matched observed point indices
    gen_idx: np.ndarray = field(default=None, repr=False)     # their generator point indices (0..n-1)


def n_range(n_obs: int) -> range:
    """Point counts to try: detections miss overlapping markers (true n above n_obs) more often
    than they add spurious ones (below)."""
    return range(max(MIN_POINTS, int(0.95 * n_obs) - 2), int(math.ceil(1.10 * n_obs)) + 3)


def _windows(stream: np.ndarray, s: int, n: int, layout: str) -> tuple[np.ndarray, np.ndarray]:
    if layout == "xy":
        return stream[s:s + n], stream[s + n:s + 2 * n]
    if layout == "yx":
        return stream[s + n:s + 2 * n], stream[s:s + n]
    w = stream[s:s + 2 * n]
    return (w[0::2], w[1::2]) if layout == "zip" else (w[1::2], w[0::2])


def _grid(X: np.ndarray, Y: np.ndarray):
    """Dilated occupancy grid of the observed points in a padded box; returns grid and mapper."""
    import cv2
    x0, x1 = float(X.min()), float(X.max())
    y0, y1 = float(Y.min()), float(Y.max())
    px, py = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
    box = (x0 - px, x1 + px, y0 - py, y1 + py)
    sx = (GRID - 1) / (box[1] - box[0])
    sy = (GRID - 1) / (box[3] - box[2])
    G = np.zeros((GRID, GRID), np.uint8)
    G[np.round((Y - box[2]) * sy).astype(int), np.round((X - box[0]) * sx).astype(int)] = 1
    r = max(1, int(round(COARSE_RADIUS * (GRID - 1) / 1.2)))
    G = cv2.dilate(G, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return G, box, sx, sy


# ---------------------------------------------------------------- coarse scan
def _block_stats(st: np.ndarray, n: int):
    """Mean and SD of every length-n window (rows: streams), from prefix sums."""
    if np.isnan(st).any():         # a NaN draw would spread to every later window of its stream
        st = np.nan_to_num(st)
    c1 = np.concatenate([np.zeros((st.shape[0], 1)), np.cumsum(st, 1)], 1)
    c2 = np.concatenate([np.zeros((st.shape[0], 1)), np.cumsum(st * st, 1)], 1)
    m = (c1[:, n:] - c1[:, :-n]) / n
    v = np.maximum((c2[:, n:] - c2[:, :-n]) / n - m * m, 1e-24)
    return m, np.sqrt(v)


def _layout_views(U1, U2, span: int, n: int, layout: str, m: int):
    """First m paired draws (x, y) of each candidate window and the (start, step) of each block."""
    if layout == "xy":
        return U1[:, :span, :m], U1[:, n:n + span, :m]
    if layout == "yx":
        return U1[:, n:n + span, :m], U1[:, :span, :m]
    if layout == "zip":
        return U2[:, :span, 0:2 * m:2], U2[:, :span, 1:2 * m:2]
    return U2[:, :span, 1:2 * m:2], U2[:, :span, 0:2 * m:2]


def _block_moments(M1, S1, M2e, S2e, M2o, S2o, span: int, n: int, layout: str):
    """(mean, sd) arrays of the x and y blocks for offsets 0..span-1."""
    if layout == "xy":
        return M1[:, :span], S1[:, :span], M1[:, n:n + span], S1[:, n:n + span]
    if layout == "yx":
        return M1[:, n:n + span], S1[:, n:n + span], M1[:, :span], S1[:, :span]
    if layout == "zip":
        return M2e[:, :span], S2e[:, :span], M2o[:, :span], S2o[:, :span]
    return M2o[:, :span], S2o[:, :span], M2e[:, :span], S2e[:, :span]


def _strided_stats(st, n: int, parity: int):
    """Mean/SD of n draws taken every other position starting at offset s + parity, for all s."""
    L = st.shape[1]
    m = np.full((st.shape[0], L), np.nan)
    sd = np.full((st.shape[0], L), np.nan)
    for r in (0, 1):                                  # offsets s with s + parity of parity r
        sub = st[:, r::2]
        mm, ss = _block_stats(sub, n)
        starts = np.arange(mm.shape[1]) * 2 + r - parity
        ok = (starts >= 0) & (starts < L)
        m[:, starts[ok]] = mm[:, ok]
        sd[:, starts[ok]] = ss[:, ok]
    return m, sd


def _scan_cpu(index: StreamIndex, ids: np.ndarray, X, Y, S: int, ns, max_keep: int):
    G, box, sx, sy = _grid(X, Y)
    cx, cy = (X.mean() - box[0]) * sx, (Y.mean() - box[2]) * sy
    kx, ky = X.std() * sx, Y.std() * sy
    from numpy.lib.stride_tricks import sliding_window_view as swv
    out = []
    for c0 in range(0, len(ids), 64):
        cid = np.asarray(ids[c0:c0 + 64])
        st = np.asarray(index.streams[cid], dtype=np.float64)
        L = st.shape[1]
        for n in ns:
            span = min(S, L - 2 * n)
            if span <= 0:
                continue
            m = min(SCORE_POINTS, n)
            M1, S1 = _block_stats(st, n)
            M2e, S2e = _strided_stats(st, n, 0)
            M2o, S2o = _strided_stats(st, n, 1)
            U1, U2 = swv(st, n, axis=1), swv(st, 2 * n, axis=1)
            for layout in LAYOUTS:
                Wx, Wy = _layout_views(U1, U2, span, n, layout, m)
                mx, sdx, my, sdy = _block_moments(M1, S1, M2e, S2e, M2o, S2o, span, n, layout)
                zx = (Wx - mx[..., None]) / sdx[..., None]
                zy = (Wy - my[..., None]) / sdy[..., None]
                for gxs, gys in SIGNS:
                    gx = np.round(cx + gxs * kx * zx).astype(np.int64)
                    gy = np.round(cy + gys * ky * zy).astype(np.int64)
                    ok = (gx >= 0) & (gx < GRID) & (gy >= 0) & (gy < GRID)
                    hit = np.zeros(gx.shape, bool)
                    hit[ok] = G[gy[ok], gx[ok]] > 0
                    score = hit.mean(2)
                    for r, s in zip(*np.nonzero(score >= MIN_SCORE)):
                        out.append((float(score[r, s]), int(cid[r]), int(s), n, layout))
    out.sort(reverse=True)
    return out[:max_keep]


def _scan_gpu(backend, ids: np.ndarray, L: int, X, Y, S: int, ns, max_keep: int):
    t = backend.t
    G, box, sx, sy = _grid(X, Y)
    Gt = t.from_numpy(G.astype(np.bool_).ravel()).to(backend.dev)
    cx, cy = float((X.mean() - box[0]) * sx), float((Y.mean() - box[2]) * sy)
    kx, ky = float(X.std() * sx), float(Y.std() * sy)
    best_v, best_c = [], []

    def stats(Xs, n):
        c1 = t.nn.functional.pad(t.cumsum(Xs.double(), 1), (1, 0))
        c2 = t.nn.functional.pad(t.cumsum(Xs.double() ** 2, 1), (1, 0))
        m = (c1[:, n:] - c1[:, :-n]) / n
        sd = t.sqrt(t.clamp((c2[:, n:] - c2[:, :-n]) / n - m * m, min=1e-24))
        return m.float(), sd.float()

    def strided(Xs, n, parity):
        Lx = Xs.shape[1]
        m = t.full((Xs.shape[0], Lx), float("nan"), device=Xs.device)
        sd = t.full_like(m, float("nan"))
        for r in (0, 1):
            mm, ss = stats(Xs[:, r::2].contiguous(), n)
            starts = t.arange(mm.shape[1], device=Xs.device) * 2 + r - parity
            ok = (starts >= 0) & (starts < Lx)
            m[:, starts[ok]] = mm[:, ok]
            sd[:, starts[ok]] = ss[:, ok]
        return m, sd

    pend_v, pend_j, pend_meta = [], [], []
    for cid, Xs in backend._chunks(ids, L):
        for n in ns:
            span = min(S, L - 2 * n)
            if span <= 0:
                continue
            m = min(SCORE_POINTS, n)
            M1, S1 = stats(Xs, n)
            M2e, S2e = strided(Xs, n, 0)
            M2o, S2o = strided(Xs, n, 1)
            U1, U2 = Xs.unfold(1, n, 1), Xs.unfold(1, 2 * n, 1)
            for layout in LAYOUTS:
                Wx, Wy = _layout_views(U1, U2, span, n, layout, m)
                mx, sdx, my, sdy = _block_moments(M1, S1, M2e, S2e, M2o, S2o, span, n, layout)
                zx = (Wx - mx[..., None]) / sdx[..., None]
                zy = (Wy - my[..., None]) / sdy[..., None]
                gxp, gxn = t.round(cx + kx * zx).int(), t.round(cx - kx * zx).int()
                gyp, gyn = t.round(cy + ky * zy).int(), t.round(cy - ky * zy).int()
                for gx, gy in ((gxp, gyp), (gxp, gyn), (gxn, gyp), (gxn, gyn)):
                    ok = (gx >= 0) & (gx < GRID) & (gy >= 0) & (gy < GRID)
                    hit = Gt[gy.clamp(0, GRID - 1) * GRID + gx.clamp(0, GRID - 1)] & ok
                    score = t.nan_to_num(hit.float().mean(2), nan=0.0)
                    k = min(max_keep, score.numel())
                    v, j = t.topk(score.reshape(-1), k)
                    pend_v.append(v)
                    pend_j.append(j)
                    pend_meta.append((n, layout, span))
        if pend_v:                                   # one host transfer per stream chunk
            V = t.stack(pend_v).cpu().numpy()
            J = t.stack(pend_j).cpu().numpy()
            for (n, layout, span), vrow, jrow in zip(pend_meta, V, J):
                for vv, jj in zip(vrow, jrow):
                    if vv < MIN_SCORE:
                        break
                    rr, ss = divmod(int(jj), span)
                    best_v.append(float(vv))
                    best_c.append((int(cid[rr]), int(ss), n, layout))
            pend_v, pend_j, pend_meta = [], [], []
    order = np.argsort(best_v)[::-1][:max_keep]
    return [(best_v[i], *best_c[i]) for i in order]


# ---------------------------------------------------------------- verification
def _binom_bits(k: int, n: int, p: float) -> float:
    from scipy.stats import binom
    if k <= 0:
        return 0.0
    ls = binom.logsf(k - 1, n, min(max(p, 1e-300), 1.0))
    return -ls / math.log(2)


def _assign(Px, Py, X, Y, radius):
    """Mutual nearest neighbours between predicted and observed points within radius."""
    from scipy.spatial import cKDTree
    to = cKDTree(np.column_stack([X, Y]))
    tp = cKDTree(np.column_stack([Px, Py]))
    d1, o_of_p = to.query(np.column_stack([Px, Py]))
    _, p_of_o = tp.query(np.column_stack([X, Y]))
    gi = np.nonzero((d1 <= radius) & (p_of_o[o_of_p] == np.arange(len(Px))))[0]
    return gi, o_of_p[gi], d1[gi]


def _refine(X, Y, wx, wy, tol):
    """Best (k, ax, bx, ay, by, gi, oi, d) over slope signs: assignment within a shrinking radius,
    least squares per axis, then a final count within tol."""
    rx, ry = float(np.ptp(X)), float(np.ptp(Y))
    best = None
    for gxs, gys in SIGNS:
        bx = gxs * X.std() / (wx.std() or 1.0)
        by = gys * Y.std() / (wy.std() or 1.0)
        ax, ay = X.mean() - bx * wx.mean(), Y.mean() - by * wy.mean()
        for frac in (0.04, 0.015, None):
            Px, Py = ax + bx * wx, ay + by * wy
            rad = tol if frac is None else max(tol, frac * max(rx, ry))
            gi, oi, d = _assign(Px, Py, X, Y, rad)
            if len(gi) < 3:
                break
            bx, ax = np.polyfit(wx[gi], X[oi], 1)
            by, ay = np.polyfit(wy[gi], Y[oi], 1)
        else:
            Px, Py = ax + bx * wx, ay + by * wy
            gi, oi, d = _assign(Px, Py, X, Y, tol)
            if best is None or len(gi) > best[0]:
                best = (len(gi), ax, bx, ay, by, gi, oi, d)
    return best


def verify(X, Y, stream, s, n, layout, sid, tol, search_bits_: float, score=0.0) -> PairedHit | None:
    wx, wy = _windows(stream, s, n, layout)
    if len(wx) < n or len(wy) < n:
        return None
    best = _refine(X, Y, wx, wy, tol)
    if best is None or best[0] < MIN_POINTS:
        return None
    k, ax, bx, ay, by, gi, oi, d = best
    if k < MIN_MATCH_SHARE * min(n, len(X)):       # a generated scatter explains most of its markers
        return None
    rx, ry = float(np.ptp(X)), float(np.ptp(Y))
    # chance rate per point: the larger of the uniform-density rate and the rate the same refit
    # achieves when the x-y pairing is scrambled (clustered markers, fitted parameters)
    p_area = min(1.0, len(X) * math.pi * tol * tol / max(rx * ry, 1e-12))
    g = np.random.default_rng(12345)
    k_null = 0
    for _ in range(NULL_PERMUTATIONS):
        nb = _refine(X, Y, wx, g.permutation(wy), tol)
        k_null = max(k_null, nb[0] if nb is not None else 0)
    p0 = min(1.0, max(p_area, (k_null + 1) / n))
    bits = _binom_bits(k, n, p0)
    param_bits = 2 * math.log2(max(rx / tol, 2)) + 2 * math.log2(max(ry / tol, 2))
    excess = bits - search_bits_ - param_bits
    if excess < evidence.MARGIN_BITS:
        return None
    return PairedHit(sid, s, n, layout, k, float(ax), float(bx), float(ay), float(by), tol,
                     float(np.sqrt(np.mean(d ** 2))), float(d.max()), p0, excess, score, oi, gi)


def match_paired(X: np.ndarray, Y: np.ndarray, precision: float, index: StreamIndex,
                 stream_ids: np.ndarray | None = None, max_offset: int | None = MAX_OFFSET,
                 backend=None, tol: float | None = None) -> list[PairedHit]:
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    ok = np.isfinite(X) & np.isfinite(Y)
    X, Y = X[ok], Y[ok]
    if len(X) < MIN_POINTS or np.ptp(X) <= 0 or np.ptp(Y) <= 0:
        return []
    ids = np.arange(index.n_streams) if stream_ids is None else np.asarray(stream_ids)
    if len(ids) == 0:              # e.g. a decoy index holds none of the shortlist seeds
        return []
    L = index.raw_length
    S = L if max_offset is None else min(max_offset, L)
    ns = list(n_range(len(X)))
    # marker centres in images are good to ~1 px plus JPEG/overlap error: 3x the rounding scale
    tol = tol if tol is not None else max(3 * precision, 1e-4 * max(np.ptp(X), np.ptp(Y)))
    search = math.log2(len(ids) * S * len(ns) * len(LAYOUTS) * len(SIGNS))
    if backend is not None and hasattr(backend, "t"):
        cand = _scan_gpu(backend, ids, L, X, Y, S, ns, MAX_CANDIDATES)
    else:
        cand = _scan_cpu(index, ids, X, Y, S, ns, MAX_CANDIDATES)
    hits: list[PairedHit] = []
    for score, sid, s, n, layout in cand:
        h = verify(X, Y, index.stream(sid), s, n, layout, sid, tol, search, score)
        if h is not None:
            hits.append(h)
    # one hit per stream block: overlapping windows are the same draws; keep the one explaining
    # the most markers (then the most evidence), and rank blocks by evidence
    hits.sort(key=lambda h: (-h.k, -h.excess_bits))
    out: list[PairedHit] = []
    for h in hits:
        if not any(o.stream_id == h.stream_id and abs(o.offset - h.offset) < max(o.n, h.n) for o in out):
            out.append(h)
    out.sort(key=lambda h: -h.excess_bits)
    return out[:3]
