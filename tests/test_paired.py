"""Stroke-marker extraction and paired (x, y) matching of scatter points without drawing order."""

import numpy as np
import pytest

import rngdetect.screen as screen
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.paired import match_paired
from rngdetect.report.replay import replay_script
from rngdetect.sources import raster, strokes


def _seed_ids(ix, seeds):
    return ix.stream_ids_for_seeds(seeds)


def _scatter_jpeg(path, seed=7, n=80, marker="x"):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    rng = np.random.RandomState(seed)
    x = rng.normal(220, 15, n)
    y = rng.normal(4, 1, n)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, marker=marker, c="tab:blue", s=60, linewidths=1)
    ax.grid(True, ls="--", alpha=0.5)
    fig.savefig(path, dpi=200, pil_kwargs={"quality": 85})
    plt.close(fig)


def test_paired_tolerates_missing_and_spurious(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.RandomState(7)
    x, y = rng.normal(220, 15, 90), rng.normal(4, 1, 90)
    X, Y = 11.0 * x - 1800, -110.0 * y + 1400            # image pixels, y down
    keep = np.ones(90, bool)
    keep[[3, 17, 40, 41, 55, 70, 81, 88]] = False         # missed markers
    g = np.random.default_rng(1)
    X = np.concatenate([X[keep], g.uniform(X.min(), X.max(), 6)]) + g.normal(0, 0.3, 88)
    Y = np.concatenate([Y[keep], g.uniform(Y.min(), Y.max(), 6)]) + g.normal(0, 0.3, 88)
    hits = match_paired(X, Y, 0.5, ix, _seed_ids(ix, [5, 7, 42]), max_offset=64)
    assert hits
    h = hits[0]
    assert (ix.spec(h.stream_id).name, ix.seed(h.stream_id), h.offset, h.n, h.layout) == \
        ("numpy_legacy:normal:even", 7, 0, 90, "xy")
    assert h.k >= 80 and h.by < 0


def test_paired_interleaved_layout(small_index_dir):
    ix = StreamIndex(small_index_dir)
    w = np.random.RandomState(11).normal(size=120)
    X, Y = 50 + 10 * w[0::2], 20 + 3 * w[1::2]           # x0, y0, x1, y1, ... (e.g. normal(size=(n, 2)))
    hits = match_paired(X, Y, 1e-3, ix, _seed_ids(ix, [11, 12]), max_offset=64)
    assert hits and ix.seed(hits[0].stream_id) == 11 and hits[0].layout == "zip" and hits[0].k == 60


def test_paired_rejects_unindexed_seed(small_index_dir):
    ix = StreamIndex(small_index_dir)
    g = np.random.default_rng(424242)
    X, Y = g.normal(0, 1, 80), g.normal(0, 1, 80)
    assert match_paired(X, Y, 1e-3, ix, _seed_ids(ix, [0, 1, 2, 7, 42]), max_offset=128) == []


def test_stroke_markers_found_in_jpeg(tmp_path):
    p = tmp_path / "x.jpg"
    _scatter_jpeg(p)
    import cv2
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    ser = strokes.detect(img)
    assert len(ser) == 1 and ser[0]["shape"] == "x"
    assert 70 <= len(ser[0]["centres"]) <= 90
    fams = {s.provenance.family for s in raster.extract(p) if s.provenance.extra.get("plausible", True)}
    assert any(f.startswith("stroke") for f in fams)


def test_plus_markers(tmp_path):
    p = tmp_path / "plus.png"
    _scatter_jpeg(p, marker="+")
    import cv2
    ser = strokes.detect(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    assert ser and ser[0]["shape"] == "+" and len(ser[0]["centres"]) >= 70


def test_screen_jpeg_end_to_end(small_index_dir, tmp_path):
    from rngdetect.match.gpu import available
    if not available():
        pytest.skip("paired scan over the shortlist needs CUDA to be quick")
    p = tmp_path / "scatter.jpg"
    _scatter_jpeg(p, seed=7)
    screen._INDEX = None
    res = screen.screen_file(p, small_index_dir, gpu=True, matchers=("paired",))
    assert res["error"] is None
    ph = [h for h in res["hits"] if h["kind"] == "paired"]
    assert ph and ph[0]["seed"] == 7 and ph[0]["tier"] == 2 and ph[0]["offset"] == 0
    assert "np.random.normal" in replay_script(ph[:1])
