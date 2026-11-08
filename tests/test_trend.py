"""Trend plus noise matching, and MATLAB rand equivalence."""

import numpy as np
import pytest

import rngdetect.screen as screen
from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.generators.matlab import rand_alias
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.match.trend import match_trend, scan_candidates_cpu, _kernels
from rngdetect.report.replay import replay_script
from rngdetect.sources.model import Provenance, Sequence


def seq(values, cov=None, precision=1e-6, label="x"):
    return Sequence(np.asarray(values, float), True, Provenance("test", "f", "", "fam", "y"), precision,
                    "data", None, None if cov is None else np.asarray(cov, float), label if cov is not None else "")


def _hit_streams(ix, hits):
    return [(ix.spec(h.stream_id).name, ix.seed(h.stream_id), h.offset, h.degree) for h in hits]


def test_linear_trend_plus_numpy_noise(small_index_dir):
    ix = StreamIndex(small_index_dir)
    x = np.linspace(0, 10, 50)
    np.random.seed(42)
    y = 2 * x + 1 + np.random.normal(0, 0.5, 50)
    assert match_ordered(seq(y), ix) == []                    # not an affine image of the draws
    hits = match_trend(seq(y, x), ix)
    assert hits, "trend + noise not found"
    name, seed, off, deg = _hit_streams(ix, hits)[0]
    assert (name, seed, off, deg) == ("numpy_legacy:normal:even", 42, 0, 1)
    assert hits[0].coef == pytest.approx([1, 2], abs=1e-6)
    assert hits[0].scale == pytest.approx(0.5, abs=1e-6)


def test_quadratic_trend_index_covariate_rounded(small_index_dir):
    ix = StreamIndex(small_index_dir)
    t = np.arange(80)
    g = np.random.default_rng(7)
    y = np.round(0.01 * t ** 2 - 0.5 * t + 3 + g.uniform(0, 2, 80), 3)
    hits = match_trend(seq(y, precision=5e-4), ix)
    assert hits
    name, seed, off, deg = _hit_streams(ix, hits)[0]
    assert (name, seed, off, deg) == ("numpy_pcg64:uniform", 7, 0, 2)


def test_random_x_then_noise_later_in_stream(small_index_dir):
    ix = StreamIndex(small_index_dir)
    np.random.seed(5)
    x = np.random.uniform(0, 10, 40)
    y = -0.3 * x + 4 + np.random.normal(0, 0.2, 40)
    hits = match_trend(seq(y, x), ix)
    assert hits
    name, seed, off, deg = _hit_streams(ix, hits)[0]
    assert name == "numpy_legacy:normal:even" and seed == 5 and deg == 1 and off > 0


def test_trend_rejects_unindexed_seed(small_index_dir):
    ix = StreamIndex(small_index_dir)
    x = np.linspace(0, 10, 60)
    g = np.random.default_rng(987654)
    for y in (2 * x + 1 + g.normal(0, 0.5, 60), np.sin(x) + g.gamma(2, 0.3, 60), 3 * x + 0.0 * x):
        assert match_trend(seq(y, x), ix) == []


def test_gpu_trend_candidates_match_cpu(small_index_dir):
    from rngdetect.match.gpu import available, get_backend
    if not available():
        pytest.skip("no CUDA")
    ix = StreamIndex(small_index_dir)
    x = np.linspace(0, 10, 50)
    np.random.seed(42)
    y = 2 * x + 1 + np.random.normal(0, 0.5, 50)
    r, Q, w = _kernels(y, x, 50)
    ids = np.arange(ix.n_streams)
    cpu = scan_candidates_cpu(ix, ids, r, Q, w, 0.98, 10)
    gpu = get_backend(ix).trend_candidates(ids, ix.raw_length, r, Q, w, 0.98, 10)
    assert [(s, o) for _, s, o in cpu[:3]] == [(s, o) for _, s, o in gpu[:3]]
    assert gpu[0][0] == pytest.approx(1.0, abs=1e-3)


def test_trend_end_to_end_pdf(small_index_dir, tmp_path):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    x = np.linspace(0, 20, 40)
    np.random.seed(123)
    y = 0.8 * x + 5 + np.random.normal(0, 1.5, 40)
    fig, ax = plt.subplots()
    ax.scatter(x, y, s=8)
    fig.savefig(tmp_path / "trend.pdf")
    plt.close(fig)
    screen._INDEX = None
    res = screen.screen_file(tmp_path / "trend.pdf", small_index_dir, matchers=("trend",))
    assert res["error"] is None
    th = [h for h in res["hits"] if h["kind"] == "trend" and h["axis"] == "y"]
    assert th and th[0]["seed"] == 123 and th[0]["tier"] == 1 and th[0]["extra"]["trend_degree"] == 1
    assert "trend of degree 1" in replay_script(th[:1])


def test_matlab_rand_is_numpy_legacy_uniform():
    # MATLAB: rng(0); rand(1,3) -> 0.814723686393179 0.905791937075619 0.126986816293506
    #         rng(1); rand(1,3) -> 0.417022004702574 0.720324493442158 0.000114374817345
    u = SPEC_BY_NAME["numpy_legacy:uniform"]
    assert generate(u, 5489, 3) == pytest.approx([0.814723686393179, 0.905791937075619, 0.126986816293506], abs=1e-14)
    assert generate(u, 1, 3) == pytest.approx([0.417022004702574, 0.720324493442158, 0.000114374817345], abs=1e-14)
    assert "rng(0)" in rand_alias(5489) and rand_alias(0) is None
    assert "MATLAB rng(42)" in u.snippet(42)


def test_gpu_batched_trend_matches_single(small_index_dir):
    from rngdetect.match.gpu import available, get_backend
    from rngdetect.match.trend import match_trend_many
    if not available():
        pytest.skip("no CUDA")
    ix = StreamIndex(small_index_dir)
    x = np.linspace(0, 10, 50)
    np.random.seed(42)
    y1 = 2 * x + 1 + np.random.normal(0, 0.5, 50)
    t = np.arange(30.0)
    g = np.random.default_rng(7)
    y2 = 0.01 * t ** 2 - 0.5 * t + 3 + g.uniform(0, 2, 30)
    noise = np.random.default_rng(999999).normal(size=40)
    seqs = [seq(y1, x), seq(noise), seq(y2)]
    res = match_trend_many(seqs, ix, backend=get_backend(ix))
    got = {(k, ix.seed(h.stream_id), h.offset, h.degree) for k, h in res}
    assert (0, 42, 0, 1) in got and (2, 7, 0, 2) in got and not any(k == 1 for k, *_ in got)


def test_two_level_sequence_is_skipped(small_index_dir):
    ix = StreamIndex(small_index_dir)
    y = np.array([0, 1] * 15, float)
    assert match_trend(seq(y, np.arange(30.0)), ix) == []
