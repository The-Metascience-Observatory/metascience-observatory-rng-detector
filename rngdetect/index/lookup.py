"""Query the stream index with an observed sequence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config
from ..generators import SPEC_BY_NAME, StreamSpec
from .fingerprint import buckets, invariants, observed_min_span, pack, tolerance_buckets

MAX_TOLERANCE = 8   # windows needing more neighbouring buckets than this are not looked up
# A lookup whose key ranges cover more index entries than this is not run in full. A long column of
# 3- or 4-digit values reaches it (about 5,000 entries per value for whole numbers 0-1000), and so does
# a degenerate one (all-equal spacing). Until 2026-12-20 such a sequence got no candidates at all, which
# hid a 2.8-million-value MATLAB rand table (Nature Aging 2023); now its first half is looked up, then
# its first quarter, and so on: a generated column matches from its first values, and the verifier
# then checks the whole column against each candidate.
PATHOLOGICAL = 5_000_000
PREFIX_MIN_WINDOWS = 32     # a prefix shorter than this many 4-windows is not looked up: give up


def key_ranges(values: np.ndarray, precision: float):
    """(qlo, qhi, qw, usable fraction) for one observed sequence: the sorted-key ranges to look up, the
    window index of each range, and the fraction of 4-windows precise enough to fingerprint (low for
    coarse, rounded data). The arrays are None when no window can be looked up.

    For every first-bucket neighbour i within a window's tolerance, the admissible second buckets form one
    contiguous key range in the sorted key array. Used by `StreamIndex.query` (CPU) and
    `gpu_lookup.prepare` (GPU), so both look up the same ranges."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 4:
        return None, None, None, 0.0
    t1, t2, widx, span = invariants(values, observed_min_span(values))
    if len(widx) == 0:
        return None, None, None, 0.0
    tol = tolerance_buckets(precision, span, t1, t2)
    keep = tol <= MAX_TOLERANCE
    usable = float(keep.sum()) / (len(values) - 3)
    t1, t2, widx, tol = t1[keep], t2[keep], widx[keep], tol[keep]
    if len(widx) == 0:
        return None, None, None, usable
    b1, b2 = buckets(t1), buckets(t2)
    K = int(tol.max())
    lo_keys, hi_keys, q_w = [], [], []
    for i in range(-K, K + 1):
        sel = tol >= abs(i)
        if not sel.any():
            continue
        lo_keys.append(pack(b1[sel] + i, b2[sel] - tol[sel]))
        hi_keys.append(pack(b1[sel] + i, b2[sel] + tol[sel]))
        q_w.append(widx[sel])
    if not lo_keys:                                   # no window has a usable tolerance (e.g. precision inf)
        return None, None, None, usable
    return np.concatenate(lo_keys), np.concatenate(hi_keys), np.concatenate(q_w).astype(np.int64), usable


def default_min_support(n: int) -> int:
    return max(config.MIN_SUPPORT, n // 100)


def shrink_prefix(qlo: np.ndarray, qhi: np.ndarray, qw: np.ndarray, min_support: int, n: int):
    """The key ranges of the first half of the 4-windows of an n-value sequence, as
    (qlo, qhi, qw, min_support, n_prefix), or None when that prefix has fewer than PREFIX_MIN_WINDOWS
    windows. A default min_support is recomputed for the prefix; one passed by the caller is kept.
    Used by `StreamIndex.query` and `GpuFingerprints.query_batch`, so both shorten alike."""
    w = (n - 3) // 2
    if w < PREFIX_MIN_WINDOWS:
        return None
    keep = qw < w
    n2 = w + 3
    if min_support == default_min_support(n):
        min_support = default_min_support(n2)
    return qlo[keep], qhi[keep], qw[keep], min_support, n2


@dataclass
class Candidate:
    stream_id: int
    offset: int          # stream position that lines up with observed index 0
    support: int         # number of agreeing fingerprint windows


class StreamIndex:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or config.index_dir())
        if not (self.path / "meta.json").exists():
            raise FileNotFoundError(f"No index at {self.path}; run `rngdetect build-index` first")
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.shards = []
        for sh in self.meta.get("shards", []):
            n = sh["name"]
            self.shards.append((np.load(self.path / f"{n}_keys.npy", mmap_mode="r"),
                                np.load(self.path / f"{n}_ids.npy", mmap_mode="r"),
                                np.load(self.path / f"{n}_pos.npy", mmap_mode="r")))
        self.streams = np.load(self.path / "streams.npy", mmap_mode="r")
        self._spec = [SPEC_BY_NAME[s["spec"]] for s in self.meta["streams"]]
        self._seed = np.array([s["seed"] for s in self.meta["streams"]], dtype=np.int64)
        self.raw_length = int(self.meta["raw_length"])
        self.prefix_lookups = 0      # lookups run on a prefix (see PATHOLOGICAL)
        self.lookups_given_up = 0    # lookups that found too many entries even on the shortest prefix

    # ----- descriptions -------------------------------------------------
    def spec(self, stream_id: int) -> StreamSpec:
        return self._spec[stream_id]

    def seed(self, stream_id: int) -> int:
        return int(self._seed[stream_id])

    def stream(self, stream_id: int) -> np.ndarray:
        return np.asarray(self.streams[stream_id])

    def stream_ids_for_seeds(self, seeds) -> np.ndarray:
        return np.nonzero(np.isin(self._seed, list(seeds)))[0]

    @property
    def n_streams(self) -> int:
        return len(self._spec)

    # ----- stage A ------------------------------------------------------
    @staticmethod
    def usable_fraction(values: np.ndarray, precision: float) -> float:
        """Fraction of 4-windows precise enough to fingerprint. Low for coarse (rounded) data."""
        return key_ranges(values, precision)[3]

    def query(self, values: np.ndarray, precision: float, min_support: int | None = None,
              restrict_streams: np.ndarray | None = None) -> list[Candidate]:
        """Candidates (stream, offset, support), best first. A sequence whose lookup would cover more
        than PATHOLOGICAL index entries is looked up on its first half, quarter, ... (`shrink_prefix`);
        `prefix_lookups` and `lookups_given_up` count those that were shortened and those that still
        got nothing, so a run can report them."""
        values = np.asarray(values, dtype=np.float64)
        qlo, qhi, qw, _ = key_ranges(values, precision)
        if qlo is None:
            return []
        n = len(values)
        if min_support is None:
            min_support = default_min_support(n)
        shortened = False
        while True:
            out = self._lookup(qlo, qhi, qw, min_support, n, restrict_streams)
            if out is not None:
                self.prefix_lookups += shortened
                return out
            shortened = True
            nxt = shrink_prefix(qlo, qhi, qw, min_support, n)
            if nxt is None:
                self.lookups_given_up += 1
                return []
            qlo, qhi, qw, min_support, n = nxt

    def _lookup(self, qlo, qhi, qw, min_support: int, n: int, restrict_streams) -> list[Candidate] | None:
        """One lookup of the given key ranges; None when they cover more than PATHOLOGICAL entries."""
        id_parts, off_parts = [], []
        total = 0
        for keys, sids, spos in self.shards:
            lo = np.searchsorted(keys, qlo, side="left")
            hi = np.searchsorted(keys, qhi, side="right")
            nz = np.nonzero(hi > lo)[0]
            if len(nz) == 0:
                continue
            counts = hi[nz] - lo[nz]
            total += int(counts.sum())
            if total > PATHOLOGICAL:
                return None
            # vectorised concatenation of the ranges [lo, hi)
            starts = np.repeat(lo[nz] - np.cumsum(np.concatenate([[0], counts[:-1]])), counts)
            idx = starts + np.arange(int(counts.sum()))
            wrep = np.repeat(qw[nz], counts)
            id_parts.append(np.asarray(sids[idx]).astype(np.int64))
            off_parts.append(np.asarray(spos[idx]).astype(np.int64) - wrep)
        if not id_parts:
            return []
        ids = np.concatenate(id_parts)
        offsets = np.concatenate(off_parts)
        if restrict_streams is not None:
            m = np.isin(ids, restrict_streams)
            ids, offsets = ids[m], offsets[m]
        if len(ids) == 0:
            return []
        combo = ids * (2 * self.raw_length) + (offsets + self.raw_length)
        uniq, cnt = np.unique(combo, return_counts=True)
        good = cnt >= min_support
        out = []
        for c, k in zip(uniq[good], cnt[good]):
            sid = int(c // (2 * self.raw_length))
            off = int(c % (2 * self.raw_length)) - self.raw_length
            if off < -n:                  # negative offsets: the block starts later in obs (reseeding)
                continue
            out.append(Candidate(sid, off, int(k)))
        out.sort(key=lambda c: -c.support)
        return out
