"""Optional CUDA backend (PyTorch) for the two dense scans.

The GPU only proposes candidates: window-moment pre-screening for order-free matching and
sliding correlation for coarse sequences. Every candidate is then verified exactly, in float64
on the CPU, by the same code as the CPU path, so results do not depend on the backend except
through which candidates get proposed.

Streams are kept resident on the device in float32 (moments and correlations are only used to
pre-screen, where float32 storage is ample); sums are accumulated in float64 chunk by chunk.
Memory: the shortlist is ~40 MB per process. The trend pass and `--deep` keep every stream
resident (about 2 GB per process with the main index) plus ~1 GB of working space per chunk, so
use few workers. Up to four stream sets are cached, least recently used dropped first.
"""

from __future__ import annotations

import numpy as np

_BACKEND = None


def available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def get_backend(index, device: str = "cuda", chunk: int = 512) -> "GpuBackend":
    global _BACKEND
    if _BACKEND is None or _BACKEND.index is not index:
        _BACKEND = GpuBackend(index, device, chunk)
    return _BACKEND


class GpuBackend:
    def __init__(self, index, device: str = "cuda", chunk: int = 512):
        import torch
        self.t = torch
        self.index = index
        self.dev = torch.device(device)
        self.chunk = chunk
        self._resident: dict[tuple, list] = {}

    # ---------------------------------------------------------------- residency
    def _chunks(self, ids: np.ndarray, L: int) -> list:
        ids = np.asarray(ids, dtype=np.int64)
        key = (ids.tobytes(), int(L))
        r = self._resident.pop(key, None)
        if r is not None:
            self._resident[key] = r                      # most recently used last
        if r is None:
            # Four sets are in use per file (shortlist at two lengths, the file type's native streams,
            # every stream). Only the least recently used set is dropped, so the 2 GB all-streams copy
            # is not uploaded again for every file.
            while len(self._resident) >= 4:
                self._resident.pop(next(iter(self._resident)))
                self.t.cuda.empty_cache()
            r = []
            for c0 in range(0, len(ids), self.chunk):
                cid = ids[c0:c0 + self.chunk]
                host = np.asarray(self.index.streams[cid, :L], dtype=np.float32)
                r.append((cid, self.t.from_numpy(host).to(self.dev)))
            self._resident[key] = r
        return r

    def _wsum(self, X, n: int):
        c = self.t.nn.functional.pad(self.t.cumsum(X, dim=1), (1, 0))
        return (c[:, n:] - c[:, :-n]) / n, c

    # ---------------------------------------------------------------- order-free pre-screen
    def candidate_windows(self, ids: np.ndarray, L: int, n: int, g1o: float, g2o: float,
                          tol_g: float, max_keep: int) -> tuple[np.ndarray, np.ndarray]:
        """(stream ids, offsets) of length-n windows whose |skewness| and kurtosis match."""
        t = self.t
        sids, cols, errs = [], [], []
        for cid, G in self._chunks(ids, L):
            Gd = G.to(t.float64)
            s1, _ = self._wsum(Gd, n)
            X = Gd * Gd
            s2, _ = self._wsum(X, n)
            X *= Gd
            s3, _ = self._wsum(X, n)
            m2 = s2 - s1 * s1
            m3 = s3 - 3 * s1 * s2 + 2 * s1 ** 3
            err = ((m3 / m2.pow(1.5)).abs() - abs(g1o)).abs()
            del m3
            idx = (err <= tol_g).nonzero()
            if idx.numel():
                rr, cc = idx[:, 0], idx[:, 1]
                X *= Gd                                      # S^4
                c4 = t.nn.functional.pad(t.cumsum(X, dim=1), (1, 0))
                a1, a2, a3 = s1[rr, cc], s2[rr, cc], s3[rr, cc]
                a4 = (c4[rr, cc + n] - c4[rr, cc]) / n
                mm2 = a2 - a1 ** 2
                mm4 = a4 - 4 * a1 * a3 + 6 * a1 ** 2 * a2 - 3 * a1 ** 4
                e2 = ((mm4 / mm2 ** 2) - g2o).abs()
                keep = e2 <= 3 * tol_g
                rr, cc = rr[keep], cc[keep]
                if rr.numel():
                    e = err[rr, cc] + e2[keep] / 3          # rank on both moments
                    sids.append(t.as_tensor(cid, device=self.dev)[rr].cpu().numpy())
                    cols.append(cc.cpu().numpy())
                    errs.append(e.cpu().numpy())
                del c4
            del Gd, X, s1, s2, s3, m2, err
        if not sids:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        sids, cols, errs = np.concatenate(sids), np.concatenate(cols), np.concatenate(errs)
        if len(sids) > max_keep:
            sel = np.argsort(errs)[:max_keep]
            sids, cols = sids[sel], cols[sel]
        return sids.astype(np.int64), cols.astype(np.int64)

    # ---------------------------------------------------------------- coarse correlation scan
    def correlation_candidates(self, ids: np.ndarray, L: int, yc: np.ndarray, w: np.ndarray,
                               r_min: float, max_keep: int) -> list[tuple[float, int, int]]:
        """(r, stream id, offset) for offsets where the leading values correlate with the stream."""
        t = self.t
        m = len(yc)
        vy = float(yc @ yc)
        nw = float(w.sum())
        ky = t.as_tensor(yc, dtype=t.float32, device=self.dev).view(1, 1, m)
        kw = t.as_tensor(w, dtype=t.float32, device=self.dev).view(1, 1, m)
        out: list[tuple[float, int, int]] = []
        for cid, G in self._chunks(ids, L):
            X = G.unsqueeze(1)                                  # (c, 1, L)
            dots = t.nn.functional.conv1d(X, ky).squeeze(1).double()
            s1 = t.nn.functional.conv1d(X, kw).squeeze(1).double()
            s2 = t.nn.functional.conv1d(X * X, kw).squeeze(1).double()
            vx = s2 - s1 * s1 / nw
            r = dots.abs() / (vx * vy).sqrt()
            idx = (r >= r_min).nonzero()
            if idx.numel():
                rv = r[idx[:, 0], idx[:, 1]].cpu().numpy()
                rows = idx[:, 0].cpu().numpy()
                offs = idx[:, 1].cpu().numpy()
                out.extend((float(a), int(cid[b]), int(c)) for a, b, c in zip(rv, rows, offs))
            del dots, s1, s2, vx, r
        out.sort(reverse=True)
        return out[:max_keep]

    # ---------------------------------------------------------------- trend plus noise
    def trend_candidates(self, ids: np.ndarray, L: int, r: np.ndarray, Q: np.ndarray, w: np.ndarray,
                         rho_min: float, max_keep: int) -> list[tuple[float, int, int]]:
        """(rho, stream id, offset) where the de-trended prefix r correlates with the de-trended
        stream window (see match/trend.py). One conv1d with 2 + p kernels per stream chunk."""
        t = self.t
        m = len(r)
        p = Q.shape[1]
        vr = float(r @ r)
        K = np.zeros((2 + p, 1, m), dtype=np.float32)
        K[0, 0] = r
        K[1, 0] = w                               # applied to X^2: |w|^2 over the kept points
        K[2:, 0] = Q.T
        kern = t.as_tensor(K, device=self.dev)
        out: list[tuple[float, int, int]] = []
        for cid, G in self._chunks(ids, L):
            X = G.unsqueeze(1)                                        # (c, 1, L)
            A = t.nn.functional.conv1d(X, kern[[0] + list(range(2, 2 + p))])   # (c, 1+p, L-m+1)
            s2 = t.nn.functional.conv1d(X * X, kern[1:2]).squeeze(1).double()
            dot = A[:, 0].double()
            proj = A[:, 1:].double()
            res = (s2 - (proj * proj).sum(dim=1)).clamp_min(1e-30)
            rho = dot.abs() / (res * vr).sqrt()
            idx = (rho >= rho_min).nonzero()
            if idx.numel():
                if idx.shape[0] > 4 * max_keep:
                    vals = rho[idx[:, 0], idx[:, 1]]
                    top = t.topk(vals, 4 * max_keep).indices
                    idx = idx[top]
                rv = rho[idx[:, 0], idx[:, 1]].cpu().numpy()
                rows = idx[:, 0].cpu().numpy()
                offs = idx[:, 1].cpu().numpy()
                out.extend((float(a), int(cid[b]), int(c)) for a, b, c in zip(rv, rows, offs))
            del A, s2, dot, proj, res, rho
        out.sort(reverse=True)
        return out[:max_keep]

    def trend_candidates_batch(self, ids: np.ndarray, L: int, items: list, rho_min: float, max_keep: int,
                               max_batch: int = 64, budget_bytes: float = 1.5e9) -> list[list[tuple[float, int, int]]]:
        """trend_candidates for many (r, Q, w) items at once: one convolution serves a whole batch,
        which amortises the pass over the resident streams. Q is zero-padded to the same width
        (zero columns add nothing to the projection) and kernels to the longest prefix (windows
        then end at L - M, losing at most M - m offsets at the very end of each stream)."""
        t = self.t
        out: list[list] = [[] for _ in items]
        P = max(it[1].shape[1] for it in items)
        for b0 in range(0, len(items), max_batch):
            batch = items[b0:b0 + max_batch]
            B = len(batch)
            M = max(len(it[0]) for it in batch)
            K = np.zeros((B, 1 + P, M), dtype=np.float32)
            Kw = np.zeros((B, 1, M), dtype=np.float32)
            vr = np.zeros(B)
            for i, (r, Q, w) in enumerate(batch):
                m = len(r)
                nr = float(np.sqrt(r @ r)) or 1.0
                K[i, 0, :m] = r / nr                  # unit norm: keeps fp16 products in range
                K[i, 1:1 + Q.shape[1], :m] = Q.T
                Kw[i, 0, :m] = w
                vr[i] = 1.0
            # windows x kernels as one half-precision GEMM (tensor cores; fp32 accumulation)
            Kmat = t.as_tensor(K.reshape(B * (1 + P), M).T.copy(), dtype=t.float16, device=self.dev)   # (M, B(1+P))
            Kw_m = t.as_tensor(Kw.reshape(B, M).T.copy(), dtype=t.float16, device=self.dev)            # (M, B)
            Lout = L - M + 1
            per_row = Lout * (M * 4 + B * (1 + P) * 2 + B * 2 * 6)        # bytes per stream: windows, products, fp32 temps
            sub = max(1, int(budget_bytes // per_row))
            k = max_keep
            best_v = t.full((B, k), -1.0, dtype=t.float16, device=self.dev)
            best_g = t.zeros((B, k), dtype=t.int64, device=self.dev)       # global code: stream id * L + offset
            for cid, G in self._chunks(ids, L):
                cid_t = t.as_tensor(cid, dtype=t.int64, device=self.dev)
                for s0 in range(0, len(cid), sub):
                    Xh = G[s0:s0 + sub].half()
                    c = Xh.shape[0]
                    Win = Xh.unfold(1, M, 1).reshape(c * Lout, M)
                    A = (Win @ Kmat).view(c * Lout, B, 1 + P)
                    Win = (Xh * Xh).unfold(1, M, 1).reshape(c * Lout, M)
                    s2 = Win @ Kw_m                                            # (c*Lout, B), fp16
                    del Win
                    # all in fp16 (~1e-3 relative): only used to rank windows; |r| = 1 so vr = 1
                    proj = A[:, :, 1:]
                    s2 -= (proj * proj).sum(dim=2)
                    s2.clamp_(min=1e-3).rsqrt_()
                    rho = A[:, :, 0].abs_().mul_(s2)                              # (c*Lout, B)
                    del A, s2, proj
                    rho.nan_to_num_(nan=-1.0)       # a NaN draw (VBA invnormal at Rnd = 0) must not take the top-k slots
                    kk = min(k, rho.shape[0])
                    v, pos = t.topk(rho.T, kk, dim=1)                         # (B, kk)
                    g = cid_t[s0:s0 + c][pos // Lout] * L + pos % Lout
                    allv = t.cat([best_v, v], dim=1)
                    allg = t.cat([best_g, g], dim=1)
                    sel = t.topk(allv, k, dim=1).indices
                    best_v = t.gather(allv, 1, sel)
                    best_g = t.gather(allg, 1, sel)
                    del rho
            bv, bg = best_v.cpu().numpy(), best_g.cpu().numpy()
            for i in range(B):
                ok = bv[i] >= rho_min
                out[b0 + i] = sorted(((float(a), int(gc // L), int(gc % L)) for a, gc in zip(bv[i][ok], bg[i][ok])),
                                     reverse=True)
        return out
