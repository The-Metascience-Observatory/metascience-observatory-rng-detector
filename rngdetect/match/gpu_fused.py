"""Fused Triton kernel for the coarse correlation scan at corpus scale.

The scan correlates the leading m <= 64 values of each query sequence, and sliding windows of 12 to 32
values further down it (`prepare_windows`), with every window of every
indexed stream (32k streams x 16k offsets = 5e8 windows per query). Done with dense matrix
products it is memory bound: each query produces 5e8 correlations that are written out, then
thresholded. This kernel computes the three window sums (dot with the centred query, sum and sum
of squares under the query's point mask) as tensor-core products on tiles, forms r in registers
and writes out only windows with r >= the query's threshold.

Inputs are fp16 (streams resident on the device, about 1 GB for the 32,038-stream main index); products
accumulate in fp32. That only ranks windows: every candidate is verified exactly in float64 on the
CPU (`ordered.verify_candidate`), as in the unfused path.

The per-query threshold follows from the value precision: a true window differs from the
observed values only by rounding (variance prec^2/3 for half-unit prec), so
1 - r ~ prec^2 / (6 sd^2). The threshold sits 10x further out, less FP16_SLACK for the fp16
inputs, floored at 0.9 and capped at 0.999.
"""

from __future__ import annotations

import math

import numpy as np

PREFIX_MAX = 64
R_FLOOR = 0.9
R_CEIL = 0.999
FP16_SLACK = 1e-3          # fp16 inputs lower a true window's r by up to ~2e-4 (measured)
MAX_PER_QUERY = 60


def r_threshold(values: np.ndarray, precision: float) -> float:
    sd = float(np.std(values))
    if sd <= 0:
        return 2.0
    return float(min(R_CEIL, max(R_FLOOR, 1.0 - 10.0 * precision * precision / (6.0 * sd * sd) - FP16_SLACK)))


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def corr_kernel(S, L, n_tiles, YC, Wm, NW, MLEN, RMIN, n_q, q_stride,
                    out_b, out_s, out_o, out_r, counter, cap, QCNT,
                    M: tl.constexpr, BO: tl.constexpr, BB: tl.constexpr):
        pid = tl.program_id(0)
        qb = tl.program_id(1)
        s = pid // n_tiles
        t = pid % n_tiles
        o = t * BO + tl.arange(0, BO)
        j = tl.arange(0, M)
        pos = o[:, None] + j[None, :]
        X = tl.load(S + s.to(tl.int64) * L + pos, mask=pos < L, other=0.0)          # (BO, M) fp16
        b = qb * BB + tl.arange(0, BB)
        bm = b < n_q
        Yt = tl.load(YC + j[:, None] * q_stride + b[None, :], mask=bm[None, :], other=0.0)   # (M, BB)
        Wt = tl.load(Wm + j[:, None] * q_stride + b[None, :], mask=bm[None, :], other=0.0)
        dot = tl.dot(X, Yt)
        s1 = tl.dot(X, Wt)
        s2 = tl.dot(X * X, Wt)
        nw = tl.load(NW + b, mask=bm, other=1.0)
        vx = s2 - s1 * s1 / nw[None, :]
        r = tl.abs(dot) / tl.sqrt(tl.maximum(vx, 1e-12))                              # |yc| = 1
        ml = tl.load(MLEN + b, mask=bm, other=M)
        rmin = tl.load(RMIN + b, mask=bm, other=2.0)
        # r > 1 is impossible in exact arithmetic; it flags fp16 cancellation, never a match
        hit = (r >= rmin[None, :]) & (r <= 1.01) & ((o[:, None] + ml[None, :]) <= L) & bm[None, :]
        nh = tl.sum(hit.to(tl.int32))
        if nh > 0:                      # a block reduction: the same value in every thread
            zero = tl.zeros((BO, BB), dtype=tl.int32)
            # per-query hit counts (bounded by the number of windows, < 2^31) tell the host which
            # queries overflowed
            bq = tl.minimum(zero + b[None, :], q_stride - 1)
            tl.atomic_add(QCNT + bq, 1, mask=hit)
            # One reservation per program on the int64 counter (it cannot wrap), slots within it
            # from an in-block prefix sum. Two earlier forms faulted on the RTX 5090 (Triton 3.4)
            # once the buffer overflowed: (1) masked-off lanes holding out-of-range addresses (Xid
            # 13), and (2) a guard `if tl.load(counter) < cap:` around a per-hit atomic: each thread
            # loads the counter itself, so while other programs bump it the threads of one program
            # can disagree and split at a branch whose atomic result goes through shared memory
            # behind a barrier, which wrote through wild addresses (Xid 31, write @ 0x0). Every
            # store address is also kept inside its buffer even where the mask is off.
            flat = tl.reshape(hit.to(tl.int32), (BO * BB,))
            excl = tl.cumsum(flat, 0) - flat
            base = tl.atomic_add(counter, nh.to(tl.int64))
            slot = base + excl.to(tl.int64)
            ok = (flat > 0) & (slot < cap)
            sl = tl.where(ok, slot, 0)
            tl.store(out_b + sl, tl.reshape(zero + b[None, :], (BO * BB,)), mask=ok)
            tl.store(out_s + sl, tl.reshape(zero + s, (BO * BB,)), mask=ok)
            tl.store(out_o + sl, tl.reshape(zero + o[:, None], (BO * BB,)), mask=ok)
            tl.store(out_r + sl, tl.reshape(r, (BO * BB,)), mask=ok)

    return corr_kernel


class FusedCorrelation:
    """Resident fp16 streams plus the fused scan. One instance per process (one CUDA context)."""

    def __init__(self, index, device: str = "cuda", cap: int = 1 << 22, BO: int = 128, BB: int = 64):
        import torch
        self.t = torch
        self.index = index
        self.dev = torch.device(device)
        self.L = int(index.raw_length)
        n = index.n_streams
        self.S = torch.empty((n, self.L), dtype=torch.float16, device=self.dev)
        for c0 in range(0, n, 1024):
            self.S[c0:c0 + 1024] = torch.from_numpy(np.asarray(index.streams[c0:c0 + 1024], dtype=np.float16)).to(self.dev)
        self.cap = cap
        self.BO, self.BB = BO, BB
        self.n_tiles = math.ceil(self.L / BO)
        self.kern = _kernel()
        i32 = dict(dtype=torch.int32, device=self.dev)
        self.out_b = torch.empty(cap, **i32)
        self.out_s = torch.empty(cap, **i32)
        self.out_o = torch.empty(cap, **i32)
        self.out_r = torch.empty(cap, dtype=torch.float32, device=self.dev)
        self.counter = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self.dropped = 0       # queries given no scan because they overflowed the candidate buffer
        self.overflowed = 0    # scans whose candidates were still cut at the buffer after every retry

    @staticmethod
    def prepare(values: np.ndarray, precision: float, clip_mask) -> tuple | None:
        """Centred, unit-norm prefix, its point mask, and the r threshold; None if unusable."""
        m = min(len(values), PREFIX_MAX)
        y = values[:m].astype(np.float64)
        w = (~clip_mask(values))[:m].astype(np.float64)
        if w.sum() < 8 or len(np.unique(y[w > 0])) < 3:     # kept points (min/max set aside) need spread
            return None
        ym = (y * w).sum() / w.sum()
        yc = (y - ym) * w
        nrm = float(np.sqrt(yc @ yc))
        if nrm <= 0:
            return None
        return yc / nrm, w, m, r_threshold(values[:m][w > 0], precision)

    @staticmethod
    def prepare_windows(values: np.ndarray, precision: float, clip_mask, need_bits: float, scan_bits: float):
        """The sliding windows of one sequence (`ordered.scan_windows`), for blocks that do not start the
        column: (starts, lengths, centred unit-norm rows, point masks, r thresholds), or None. Kept as
        compact arrays because a unit can hold tens of thousands of sequences. `need_bits` (search plus
        margin) sets the window width; `scan_bits` is log2 of the stream windows tried: a narrow window
        over values with little spread, which that many windows would pass by chance, is widened."""
        from .ordered import SCAN_WINDOW, scan_width, scan_windows
        n = len(values)
        keep = ~clip_mask(values)
        rows: dict[tuple[int, int], tuple] = {}
        for start, m in scan_windows(n, scan_width(values, precision, need_bits))[1:]:
            while True:
                w = keep[start:start + m]
                y = values[start:start + m][w]
                ok = len(y) >= 8 and len(np.unique(y)) >= 3
                thr = r_threshold(y, precision) if ok else 2.0
                ok = ok and thr < 1.0          # p-values near 1e-300 differ, but their spread underflows to 0
                wide = min(SCAN_WINDOW, n)
                chance = (len(y) - 2) / 2 * -math.log2(1.0 - thr * thr) if ok else 0.0
                if chance >= scan_bits or m >= wide:
                    break
                m = min(wide, 2 * m)
                start = min(start, n - m)
            if not ok or (start, m) in rows:
                continue
            yc = np.where(w, values[start:start + m] - y.mean(), 0.0)
            nrm = float(np.sqrt(yc @ yc))
            if nrm > 0:
                rows[(start, m)] = (yc / nrm, w, thr)
        if not rows:
            return None
        M = max(m for _, m in rows)
        Y = np.zeros((len(rows), M), dtype=np.float16)
        W = np.zeros((len(rows), M), dtype=bool)
        for k, ((_, m), (yc, w, _)) in enumerate(rows.items()):
            Y[k, :m] = yc
            W[k, :m] = w
        return (np.array([s for s, _ in rows], dtype=np.int32), np.array([m for _, m in rows], dtype=np.int32), Y, W,
                np.array([t for _, _, t in rows.values()], dtype=np.float32))

    def scan(self, preps: list[tuple], max_per_query: int = MAX_PER_QUERY) -> list[list[tuple[float, int, int]]]:
        """For each prepared query: [(r, stream id, offset)] best first, at most max_per_query."""
        out: list[list] = [[] for _ in preps]
        if not preps:
            return out
        # group by padded prefix length so short queries do not pay for long ones
        groups: dict[int, list[int]] = {}
        for i, p in enumerate(preps):
            M = 16 if p[2] <= 16 else 32 if p[2] <= 32 else 64
            groups.setdefault(M, []).append(i)
        for M, members in groups.items():
            self._scan_group(M, members, preps, out, max_per_query)
        return out

    def _scan_group(self, M: int, members: list[int], preps, out, max_per_query: int) -> None:
        t = self.t
        Q = len(members)
        qpad = max(self.BB, math.ceil(Q / self.BB) * self.BB)
        YC = np.zeros((M, qpad), dtype=np.float16)
        Wm = np.zeros((M, qpad), dtype=np.float16)
        NW = np.ones(qpad, dtype=np.float32)
        ML = np.full(qpad, M, dtype=np.int32)
        RM = np.full(qpad, 2.0, dtype=np.float32)
        for k, i in enumerate(members):
            yc, w, m, rmin = preps[i]
            YC[:m, k] = yc
            Wm[:m, k] = w
            NW[k] = w.sum()
            ML[k] = m
            RM[k] = rmin
        for attempt in range(8):       # each pass after the first drops more queries, so the buffer soon fits
            dYC = t.from_numpy(YC).to(self.dev)
            dW = t.from_numpy(Wm).to(self.dev)
            dNW = t.from_numpy(NW).to(self.dev)
            dML = t.from_numpy(ML).to(self.dev)
            dRM = t.from_numpy(RM).to(self.dev)
            qcnt = t.zeros(qpad, dtype=t.int32, device=self.dev)
            self.counter.zero_()
            grid = (self.S.shape[0] * self.n_tiles, qpad // self.BB)
            self.kern[grid](self.S, self.L, self.n_tiles, dYC, dW, dNW, dML, dRM, Q, qpad,
                            self.out_b, self.out_s, self.out_o, self.out_r, self.counter, self.cap, qcnt,
                            M=M, BO=self.BO, BB=self.BB)
            cnt = qcnt.cpu().numpy().astype(np.int64)
            if cnt.sum() <= self.cap:
                break
            # overflow: queries with far more windows above threshold than any true match needs are
            # degenerate (e.g. few distinct values); first the strictest threshold, then dropped
            heavy = cnt > 1000 * max_per_query
            if not heavy.any():
                heavy = cnt > np.sort(cnt)[-1] // 2
            if attempt == 0:
                RM[heavy] = R_CEIL
            else:
                RM[heavy] = 2.0
                self.dropped += int(heavy.sum())
        if cnt.sum() > self.cap:
            self.overflowed += 1
        k = min(int(self.counter.item()), self.cap)
        bq = self.out_b[:k].cpu().numpy()
        ss = self.out_s[:k].cpu().numpy()
        oo = self.out_o[:k].cpu().numpy()
        rr = self.out_r[:k].cpu().numpy()
        order = np.lexsort((-rr, bq))
        bq, ss, oo, rr = bq[order], ss[order], oo[order], rr[order]
        starts = np.searchsorted(bq, np.arange(Q))
        ends = np.searchsorted(bq, np.arange(Q), side="right")
        for k2, i in enumerate(members):
            a, e = starts[k2], min(ends[k2], starts[k2] + max_per_query)
            out[i] = [(float(rr[x]), int(ss[x]), int(oo[x])) for x in range(a, e)]
