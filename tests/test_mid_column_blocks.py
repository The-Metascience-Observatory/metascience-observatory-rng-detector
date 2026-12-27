"""A generated block that does not start the column, and one stacked under finer values.

The case: Source Data of 10.1038/s41586-026-10464-0, sheet Fig2d, the 10 degree column. It holds 145
sizes with three decimals, 22 whole numbers, then 150 whole numbers equal to
round(132.45 + 13.33 * z) for the first 150 normal draws of np.random.seed(42). The screen
reported nothing (2026-12-14): the column's precision came from its three-decimal cells, and the
correlation scan for coarse values aligned only the leading points. The columns here are built
with the same recipe; none of the paper's measured values are used.
"""

import numpy as np

import pytest

from rngdetect.index.lookup import StreamIndex
from rngdetect.match import gpu
from rngdetect.match.ordered import (RUN_MIN, SCAN_MAX_WINDOWS, SCAN_WINDOW, coarse_runs, match_ordered,
                                     scan_windows)
from rngdetect.report.schema import hit_from_block
from rngdetect.sources.model import Provenance, Sequence

SEEDS = [42, 123, 0, 1, 2]


def seq(values, precision):
    return Sequence(np.asarray(values, float), True, Provenance("tabular", "f", "sheet s", "10", "column"), precision)


def generated_block(n=150):
    np.random.seed(42)
    return np.round(132.45 + 13.33 * np.random.normal(0, 1, n))


def other_values(n, decimals, seed=7):
    """Stand-ins for measured sizes: draws no index stream holds (PCG64 with an unlisted seed)."""
    return np.round(np.random.default_rng(987_654_321 + seed).normal(140, 15, n), decimals)


def seed42_blocks(ix, s):
    blocks = match_ordered(s, ix, coarse_streams=ix.stream_ids_for_seeds(SEEDS))
    return [(b.obs_start, b.obs_end, b.stream_position, b.precision) for b in blocks
            if ix.seed(b.stream_id) == 42 and ix.spec(b.stream_id).name.startswith("numpy_legacy:normal")]


def test_whole_number_block_after_other_whole_numbers(small_index_dir):
    ix = StreamIndex(small_index_dir)
    for k in (5, 22, 100):
        col = np.concatenate([other_values(k, 0), generated_block()])
        assert seed42_blocks(ix, seq(col, 0.5)) == [(k, k + 150, 0, None)], k


def test_whole_number_block_before_other_whole_numbers(small_index_dir):
    ix = StreamIndex(small_index_dir)
    col = np.concatenate([generated_block(), other_values(50, 0)])
    assert seed42_blocks(ix, seq(col, 0.5)) == [(0, 150, 0, None)]


def test_block_in_the_middle_of_a_long_column(small_index_dir):
    ix = StreamIndex(small_index_dir)
    col = np.concatenate([other_values(400, 0, 1), generated_block(), other_values(300, 0, 2)])
    assert seed42_blocks(ix, seq(col, 0.5)) == [(400, 550, 0, None)]


def test_whole_number_block_under_three_decimal_values(small_index_dir):
    """The layout of the paper's column: the precision of the whole column is 0.0005."""
    ix = StreamIndex(small_index_dir)
    col = np.concatenate([other_values(145, 3), other_values(22, 0, 3), generated_block()])
    s = seq(col, 0.0005)
    assert coarse_runs(col, 0.0005) == [(145, 317, 0.5)]
    assert seed42_blocks(ix, s) == [(167, 317, 0, 0.5)]
    block = [b for b in match_ordered(s, ix, coarse_streams=ix.stream_ids_for_seeds(SEEDS))][0]
    hit = hit_from_block(s, block, ix)
    assert hit.extra["block_precision"] == 0.5 and hit.obs_start == 167 and hit.n == 150
    assert hit.observed == [float(v) for v in col[167:317]]
    assert max(abs(o - g) for o, g in zip(hit.observed, hit.generated)) < 1.0      # the fitted line, to rounding


def test_coarse_runs_only_in_mixed_decimal_columns():
    three = other_values(300, 3)
    assert coarse_runs(three, 0.0005) == []                         # one precision throughout
    assert coarse_runs(np.round(three), 0.5) == []                  # whole numbers throughout
    assert coarse_runs(three, 0.37) == []                           # not a decimal precision (marker coordinates)
    mixed = np.concatenate([three[:50], np.round(three[50:50 + RUN_MIN - 1]), three[100:150]])
    assert coarse_runs(mixed, 0.0005) == []                         # run shorter than RUN_MIN
    assert coarse_runs(np.append(np.round(three[:12], 1), three[:12].mean()), 5e-10) == [(0, 12, 0.05)]   # =AVERAGE
    mixed = np.concatenate([three[:50], np.round(three[50:90], 1), np.round(three[90:150]), three[150:]])
    assert coarse_runs(mixed, 0.0005) == [(50, 150, 0.05), (90, 150, 0.5)]


def test_scan_windows_cover_any_block_of_one_window_plus_one_stride():
    assert scan_windows(38) == [(0, 38)]                            # short column: the leading points only
    assert scan_windows(45) == [(0, 45), (0, 32), (13, 32)]
    assert scan_windows(30, 12) == [(0, 30), (0, 12), (6, 12), (12, 12), (18, 12)]
    for n in (64, 318, 1000, 5000):
        wins = scan_windows(n)[1:]
        starts = [p for p, _ in wins]
        assert len(wins) <= SCAN_MAX_WINDOWS + 1 and all(m == SCAN_WINDOW for _, m in wins)
        assert starts[0] == 0 and starts[-1] == n - SCAN_WINDOW
        stride = max(b - a for a, b in zip(starts, starts[1:]))
        for lo in range(0, n - (SCAN_WINDOW + stride) + 1, 7):      # every block this long holds a window
            assert any(lo <= p and p + SCAN_WINDOW <= lo + SCAN_WINDOW + stride for p in starts)


def test_no_match_in_mixed_columns_without_a_stream(small_index_dir):
    ix = StreamIndex(small_index_dir)
    for k in range(3):
        col = np.concatenate([other_values(120, 3, 10 + k), other_values(200, 0, 20 + k)])
        assert match_ordered(seq(col, 0.0005), ix, coarse_streams=ix.stream_ids_for_seeds(SEEDS)) == []


def test_screen_hits_carry_the_cells_label():
    """A spreadsheet hit from `screen` names its column ('col N'), so the exporter can anchor the cells."""
    from types import SimpleNamespace
    from rngdetect.report.schema import _with_cells
    tab = SimpleNamespace(source_kind="tabular", extra={"cells": "col 5"})
    fig = SimpleNamespace(source_kind="pdf_vector", extra={"cells": "col 5"})
    assert _with_cells({}, tab) == {"cells": "col 5"}
    assert _with_cells({}, fig) == {}


def test_windows_skip_values_whose_spread_underflows():
    """A gene list sorted by p-value: the first windows are distinct values near 1e-300, with a standard
    deviation of 0 in floating point. They are left out; the windows further down are kept."""
    from rngdetect.match.gpu_fused import FusedCorrelation
    v = np.concatenate([10.0 ** -np.linspace(305, 200, 80), np.random.default_rng(5).random(80).round(3)])
    got = FusedCorrelation.prepare_windows(v, 0.0005, lambda x: np.zeros(len(x), bool), 65.0, 29.0)
    assert got is not None and got[0].min() > 40 and (got[4] < 1).all()
    assert FusedCorrelation.prepare_windows(v[:80], 0.0005, lambda x: np.zeros(len(x), bool), 65.0, 29.0) is None


def corpus_blocks(small_index_dir, columns, margin=36.0):
    """(start, end, stream position, seed) of the hits per column of the corpus path: prepare, GPU, verify."""
    from rngdetect.corpus import europepmc as E
    from rngdetect.index.gpu_lookup import GpuFingerprints
    from rngdetect.match import evidence
    from rngdetect.match.gpu_fused import FusedCorrelation
    before = evidence.MARGIN_BITS
    try:
        E._init(str(small_index_dir), margin, 0)
        ix = E._W["index"]
        seqs = []
        for k, (values, precision) in enumerate(columns):
            prep = E.prepare_sequence(values, precision, ix)
            assert prep is not None
            prov = Provenance("tabular", f"f{k}", "sheet s", f"c{k}", "column", "family", None, {}).to_dict()
            seqs.append((k, values, precision, prov, prep[0], prep[1]))
        fp_c, corr_c = E.gpu_candidates(seqs, GpuFingerprints(ix), FusedCorrelation(ix, cap=1 << 18))
        res = E.verify_shard(("u", seqs, fp_c, corr_c))
    finally:
        evidence.set_margin(before)
    assert res["verify_errors"] == 0, res["verify_error_first"]
    out = [[] for _ in columns]
    for h in res["hits"]:
        out[int(h["family"][1:])].append((h["obs_start"], h["obs_end"], h["offset"], h["seed"]))
    return out


def draws(seed, skip, n, mean, sd, decimals):
    return np.round(mean + sd * np.random.RandomState(seed).normal(size=skip + n)[skip:], decimals)


needs_gpu = pytest.mark.skipif(not gpu.available(), reason="no CUDA")


@needs_gpu
def test_corpus_path_finds_blocks_that_do_not_start_the_column(small_index_dir):
    """The layouts the leading 64 values miss."""
    edited = draws(42, 0, 60, 50, 9, 1)
    edited[30] = 400.0                                                  # one changed cell in the middle
    cols = [(np.concatenate([other_values(100, 0), generated_block()]), 0.5),
            (np.concatenate([other_values(71, 4), draws(42, 200, 13, 140, 15, 4)]), 5e-5),      # last 13 of 84
            (np.concatenate([other_values(14, 3), draws(123, 40, 20, 90, 4, 3), other_values(14, 3, 9)]), 5e-4),
            (edited, 0.05)]
    got = corpus_blocks(small_index_dir, cols)
    assert (100, 250, 42) in [(a, b, s) for a, b, _, s in got[0]]
    assert (71, 84, 42) in [(a, b, s) for a, b, _, s in got[1]]
    assert (14, 34, 123) in [(a, b, s) for a, b, _, s in got[2]]
    assert {(0, 30, 42), (31, 60, 42)} <= {(a, b, s) for a, b, _, s in got[3]} or \
        any(s == 42 and b - a >= 25 for a, b, _, s in got[3])


@needs_gpu
def test_corpus_path_matches_a_column_above_its_average(small_index_dir):
    """A 15-digit =AVERAGE cell sets the column's precision, and nothing fits at that tolerance."""
    col = draws(42, 0, 23, 0.02, 0.006, 4)
    late = np.concatenate([other_values(60, 5), draws(123, 0, 40, 140, 15, 1)])      # coarse run after finer cells
    got = corpus_blocks(small_index_dir, [(np.append(col, col.mean()), 5e-10), (late, 5e-6)])
    assert [(a, b, s) for a, b, _, s in got[0]] == [(0, 23, 42)]
    assert [(a, b, s) for a, b, _, s in got[1]] == [(60, 100, 123)]


@needs_gpu
def test_corpus_path_short_block_under_assay_standards(small_index_dir):
    """13 cells of small spread end a column whose first cells are assay standards; the column's range made the tolerance too wide for the block to pass."""
    std = np.array([2.41, 1.63, 0.98, 0.52, 0.27, 0.0681, 0.0702])
    col = np.concatenate([std, np.round(0.67 + (other_values(64, 6) - 140) / 1500, 4), draws(42, 700, 13, 0.67, 0.0064, 4)])
    assert [(a, b, s) for a, b, _, s in corpus_blocks(small_index_dir, [(col, 5e-5)])[0]] == [(71, 84, 42)]


@needs_gpu
def test_corpus_path_windows_find_nothing_in_other_values(small_index_dir):
    cols = [(other_values(n, d, 100 + n + d), 0.5 * 10.0 ** -d) for n in (30, 50, 90, 300) for d in (0, 1, 2, 4)
            if n * (d + 1) > 60]
    cols += [(np.append(v, v.mean()), 5e-10) for v, _ in cols]
    assert not any(corpus_blocks(small_index_dir, cols))


def test_corpus_rows_get_the_leading_values_only(small_index_dir):
    from rngdetect.corpus.europepmc import prepare_sequence
    ix = StreamIndex(small_index_dir)
    v = other_values(120, 1)
    v[100:] = np.round(v[100:])
    col, row = prepare_sequence(v, 0.05, ix)[1], prepare_sequence(v, 0.05, ix, "row")[1]
    assert col.lead is not None and len(col.windows[0]) >= 6 and col.runs
    assert row.lead is not None and row.windows is None and row.runs == []
