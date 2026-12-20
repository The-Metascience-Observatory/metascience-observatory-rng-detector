"""The GPU backend must propose every candidate the CPU path accepts (skipped without CUDA)."""

import numpy as np
import pytest

from rngdetect.index.lookup import StreamIndex
from rngdetect.match import gpu
from rngdetect.match.ordered import match_ordered
from rngdetect.match.sorted_match import match_sorted
from rngdetect.sources.model import Provenance, Sequence

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA")


def seq(values, precision, ordered=True):
    return Sequence(np.asarray(values, float), ordered, Provenance("test", "f", "", "fam", "y"), precision)


def key(hits, ix):
    return sorted((h.n, ix.spec(h.stream_id).name, ix.seed(h.stream_id), h.offset) for h in hits)


def test_sorted_gpu_matches_cpu_on_fig6b(small_index_dir):
    ix = StreamIndex(small_index_dir)
    be = gpu.GpuBackend(ix)
    rng = np.random.RandomState(123)
    groups = []
    for n_high in (17, 18):
        p = np.concatenate([rng.uniform(0.90, 0.99, n_high), rng.uniform(0.01, 0.49, 20 - n_high)])
        rng.shuffle(p)
        groups.append(281.13 - 69.26 * p)
    for g in groups:
        s = seq(g, 1e-6)
        cpu = match_sorted(s, ix)
        gpu_hits = match_sorted(s, ix, backend=be)
        assert cpu and key(cpu, ix) == key(gpu_hits, ix)
    names = {ix.spec(h.stream_id).name for g in groups for h in match_sorted(seq(g, 1e-6), ix, backend=be)}
    assert names == {"numpy_legacy:uniform", "numpy_legacy:uniform:w1"}


def test_correlation_gpu_matches_cpu_on_coarse_column(small_index_dir):
    ix = StreamIndex(small_index_dir)
    be = gpu.GpuBackend(ix)
    np.random.seed(42)
    col = np.round(np.random.normal(0.85, 0.05, 30), 2)
    ids = np.arange(ix.n_streams)
    cpu = match_ordered(seq(col, 0.005), ix, coarse_streams=ids)
    g = match_ordered(seq(col, 0.005), ix, coarse_streams=ids, backend=be)
    assert cpu and [(b.obs_start, b.obs_end, b.stream_id, b.offset) for b in cpu] == \
        [(b.obs_start, b.obs_end, b.stream_id, b.offset) for b in g]


def test_gpu_rejects_real_data(small_index_dir):
    ix = StreamIndex(small_index_dir)
    be = gpu.GpuBackend(ix)
    rng = np.random.default_rng(31337)
    for _ in range(5):
        assert match_sorted(seq(rng.normal(0, 1, 30), 1e-5), ix, backend=be) == []
        assert match_ordered(seq(np.round(rng.normal(0.8, 0.05, 40), 2), 0.005), ix,
                             coarse_streams=np.arange(ix.n_streams), backend=be) == []


def test_gpu_prefix_lookup_matches_cpu(small_index_dir, monkeypatch):
    """A lookup over lookup.PATHOLOGICAL entries is shortened to a prefix alike on the GPU and the CPU."""
    from rngdetect.generators import SPEC_BY_NAME, generate
    from rngdetect.index import gpu_lookup, lookup
    ix = StreamIndex(small_index_dir)
    stream = generate(SPEC_BY_NAME["numpy_legacy:uniform"], 42, 8000)
    long_col = np.round(stream[10:4010] * 1000)
    short_col = np.round(stream[100:160] * 1000)
    qlo, qhi, _, _ = lookup.key_ranges(long_col, 0.5)
    limit = sum(int((np.searchsorted(k, qhi, "right") - np.searchsorted(k, qlo, "left")).clip(0).sum())
                for k, _, _ in ix.shards) // 5
    monkeypatch.setattr(lookup, "PATHOLOGICAL", limit)
    monkeypatch.setattr(gpu_lookup, "PATHOLOGICAL", limit)
    fp = gpu_lookup.GpuFingerprints(ix)
    got = fp.query_batch([gpu_lookup.prepare(c, 0.5) for c in (long_col, short_col)])
    for col, g in zip((long_col, short_col), got):
        cpu = [(c.support, c.stream_id, c.offset) for c in ix.query(col, 0.5)]
        assert g == sorted(cpu, key=lambda x: (-x[0], x[1] * 16000 + x[2]))[:60]
    assert ix.seed(got[0][0][1]) == 42 and got[0][0][2] == 10
    assert fp.prefix_lookups == 1 and ix.prefix_lookups == 1
