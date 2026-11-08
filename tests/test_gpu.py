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
