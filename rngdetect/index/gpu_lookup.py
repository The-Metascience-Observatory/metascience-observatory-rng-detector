"""Stage A fingerprint lookup on the GPU, batched across many sequences.

Same result as `StreamIndex.query` (same candidates, same supports, same order), but the sorted
key arrays of every shard are resident on the device (about 7.5 GB for the main index: 469M int64 keys
plus int32 stream ids and positions) and the range queries of thousands of sequences run as one
`searchsorted` per shard. On the CPU each query costs ~6 ms, almost all of it in `searchsorted` on
memory-mapped keys, which made the corpus table screen CPU bound.

`prepare` is the CPU half (invariants, tolerances, key ranges); workers run it. `query_batch`
is the device half; the process that owns the GPU runs it.
"""

from __future__ import annotations

import numpy as np

from .lookup import PATHOLOGICAL, default_min_support, key_ranges, shrink_prefix


def prepare_fraction(values: np.ndarray, precision: float, min_support: int | None = None):
    """((qlo, qhi, qw, min_support, n) or None if nothing to look up, usable fraction of 4-windows)."""
    qlo, qhi, qw, usable = key_ranges(values, precision)
    if qlo is None:
        return None, usable
    if min_support is None:
        min_support = default_min_support(len(values))
    return (qlo, qhi, qw, int(min_support), len(values)), usable


def prepare(values: np.ndarray, precision: float, min_support: int | None = None):
    """(qlo, qhi, qw, min_support, n) key ranges of one sequence, or None if nothing to look up."""
    return prepare_fraction(values, precision, min_support)[0]


class GpuFingerprints:
    def __init__(self, index, device: str = "cuda", max_ranges: int = 1 << 18, max_entries: int = 20_000_000):
        import torch
        self.t = torch
        self.dev = torch.device(device)
        self.index = index
        self.L = int(index.raw_length)
        self.NS = int(index.n_streams)
        self.shards = []
        for keys, sids, spos in index.shards:
            self.shards.append((torch.from_numpy(np.array(keys)).to(self.dev),
                                torch.from_numpy(np.array(sids)).to(self.dev),
                                torch.from_numpy(np.array(spos)).to(self.dev)))
        self.max_ranges = max_ranges
        self.max_entries = max_entries
        self.prefix_lookups = 0      # as StreamIndex: lookups run on a prefix (see lookup.PATHOLOGICAL)
        self.lookups_given_up = 0

    def query_batch(self, preps: list, max_candidates: int = 60) -> list[list[tuple[int, int, int]]]:
        """For each prepared sequence: [(support, stream id, offset)], best first, as StreamIndex.query.
        A sequence covering more than PATHOLOGICAL entries is looked up again on its first half, quarter,
        ... (`lookup.shrink_prefix`), as on the CPU."""
        out: list[list] = [[] for _ in preps]
        preps = list(preps)
        todo = list(range(len(preps)))
        shortened: set[int] = set()
        while todo:
            over = self._batch(todo, preps, out, max_candidates)
            todo = []
            for i in over:
                nxt = shrink_prefix(*preps[i])
                if nxt is None:
                    self.lookups_given_up += 1
                    shortened.discard(i)
                    continue
                preps[i] = nxt
                shortened.add(i)
                todo.append(i)
        self.prefix_lookups += len(shortened)
        return out

    def _batch(self, todo: list[int], preps, out, max_candidates: int) -> list[int]:
        """Look up the sequences `todo` in groups; the ones over PATHOLOGICAL are returned, untouched."""
        over: list[int] = []
        group: list[int] = []
        n_ranges = 0
        for i in todo:
            p = preps[i]
            if p is None:
                continue
            if group and n_ranges + len(p[0]) > self.max_ranges:
                over += self._group(group, preps, out, max_candidates)
                group, n_ranges = [], 0
            group.append(i)
            n_ranges += len(p[0])
        if group:
            over += self._group(group, preps, out, max_candidates)
        return over

    def _group(self, members: list[int], preps, out, max_candidates: int) -> list[int]:
        """Fill `out` for `members`; return those over PATHOLOGICAL (no candidates filled)."""
        t = self.t
        dev = self.dev
        twoL = 2 * self.L
        qlo = t.from_numpy(np.concatenate([preps[i][0] for i in members])).to(dev)
        qhi = t.from_numpy(np.concatenate([preps[i][1] for i in members])).to(dev)
        qw = t.from_numpy(np.concatenate([preps[i][2] for i in members])).to(dev)
        qs = t.from_numpy(np.concatenate([np.full(len(preps[i][0]), k, dtype=np.int64)
                                          for k, i in enumerate(members)])).to(dev)
        G = len(members)
        minsup = t.tensor([preps[i][3] for i in members], dtype=t.int64, device=dev)
        nvals = t.tensor([preps[i][4] for i in members], dtype=t.int64, device=dev)
        # pass 1: range bounds per shard and the number of matching entries per sequence
        totals = t.zeros(G, dtype=t.int64, device=dev)
        bounds = []
        for keys, sids, spos in self.shards:
            lo = t.searchsorted(keys, qlo)
            hi = t.searchsorted(keys, qhi, right=True)
            nz = (hi > lo).nonzero().squeeze(1)
            totals.index_add_(0, qs[nz], (hi - lo)[nz])
            bounds.append((lo[nz], (hi - lo)[nz], nz))
        # sequences with more entries than the CPU path tolerates get no candidates, as there.
        # The rest are split into sub-groups of at most max_entries entries (one sequence may exceed it).
        tot = totals.cpu().numpy()
        over = [i for k, i in enumerate(members) if tot[k] > PATHOLOGICAL]
        sub = np.full(G, -1, dtype=np.int64)
        acc, g = 0, 0
        for k in range(G):
            if tot[k] == 0 or tot[k] > PATHOLOGICAL:
                continue
            if acc and acc + tot[k] > self.max_entries:
                g, acc = g + 1, 0
            sub[k] = g
            acc += tot[k]
        sub_t = t.from_numpy(sub).to(dev)
        res_seq, res_sid, res_off, res_cnt = [], [], [], []
        for gi in range(g + 1 if (sub >= 0).any() else 0):
            combos = []
            for (lo, c, nz), (keys, sids, spos) in zip(bounds, self.shards):
                m = sub_t[qs[nz]] == gi
                if not bool(m.any()):
                    continue
                lo_m, c_m, nz_m = lo[m], c[m], nz[m]
                n = int(c_m.sum())
                excl = t.cumsum(c_m, 0) - c_m
                idx = t.repeat_interleave(lo_m, c_m) + (t.arange(n, device=dev) - t.repeat_interleave(excl, c_m))
                sid = sids[idx].long()
                off = spos[idx].long() - t.repeat_interleave(qw[nz_m], c_m)
                sq = t.repeat_interleave(qs[nz_m], c_m)
                combos.append((sq * self.NS + sid) * twoL + off + self.L)
                del excl, idx, sid, off, sq
            if not combos:
                continue
            allc = t.cat(combos)
            del combos
            uniq, cnt = t.unique(allc, return_counts=True)
            del allc
            seq = uniq // (self.NS * twoL)
            rest = uniq % (self.NS * twoL)
            sid = rest // twoL
            off = rest % twoL - self.L
            good = (cnt >= minsup[seq]) & (off >= -nvals[seq])
            res_seq.append(seq[good].cpu().numpy())
            res_sid.append(sid[good].cpu().numpy())
            res_off.append(off[good].cpu().numpy())
            res_cnt.append(cnt[good].cpu().numpy())
            del uniq, cnt, seq, rest, sid, off, good
        if not res_seq:
            return over
        seq, sid, off, cnt = (np.concatenate(x) for x in (res_seq, res_sid, res_off, res_cnt))
        # per sequence: support descending, then (stream, offset) ascending, as the CPU path's stable sort
        order = np.lexsort((sid * twoL + off, -cnt, seq))
        seq, sid, off, cnt = seq[order], sid[order], off[order], cnt[order]
        starts = np.searchsorted(seq, np.arange(G))
        ends = np.searchsorted(seq, np.arange(G), side="right")
        for k, i in enumerate(members):
            a, e = starts[k], min(ends[k], starts[k] + max_candidates)
            out[i] = [(int(cnt[x]), int(sid[x]), int(off[x])) for x in range(a, e)]
        return over
