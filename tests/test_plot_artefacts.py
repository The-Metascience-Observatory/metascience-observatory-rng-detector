"""Plot jitter in vector PDFs is a screen artefact (tier 3); the data axis of the same plot is not.

Run through the corpus path (`rngdetect fileset`), which is where PDF screens match: the role a
figure adapter assigns must survive to the hit (it was once reset to 'data' in verification).
"""

import json

import numpy as np
import pytest

from rngdetect.corpus import fileset
from rngdetect.match import evidence
from rngdetect.sources.common import strip_jitter


@pytest.fixture(autouse=True)
def _restore_margin():
    old = evidence.MARGIN_BITS
    yield
    evidence.set_margin(old)


def _strip_plot(path, jitter_seed=None, data_seed=None, per_call=True):
    """Three categories of 40 points, x = category + uniform jitter, y = values (ggplot/seaborn style)."""
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    real = np.random.default_rng(987654)                  # outside the test index
    if jitter_seed is not None:
        np.random.seed(jitter_seed)
        jit = np.random.uniform(-0.2, 0.2, 120)
    else:
        jit = real.uniform(-0.2, 0.2, 120)
    if data_seed is not None:
        g = np.random.RandomState(data_seed)
        ys = g.normal(10, 2, 120)
    else:
        ys = real.gamma(5, 2, 120)
    xs = np.repeat([0, 1, 2], 40) + jit
    fig, ax = plt.subplots()
    if per_call:
        for k in range(3):
            ax.scatter(xs[40 * k:40 * (k + 1)], ys[40 * k:40 * (k + 1)], s=8)
    else:
        ax.scatter(xs, ys, s=8)
    ax.set_xticks([0, 1, 2], ["wild type", "mutant a", "mutant b"])
    fig.savefig(path)
    plt.close(fig)


def _hits(out):
    return [json.loads(l) for f in sorted((out / "files").glob("*.jsonl")) for l in f.read_text().splitlines()]


def test_strip_rule():
    panel = (0, 0, 300, 200)
    strip_x = np.linspace(100, 130, 40)                    # 10% of the panel width
    spread_y = np.linspace(10, 190, 40)                    # 90% of its height
    assert strip_jitter(strip_x, spread_y, panel, "x")
    assert not strip_jitter(spread_y, strip_x, panel, "y")
    assert not strip_jitter(np.linspace(10, 290, 40), spread_y, panel, "x")    # an ordinary scatter
    assert not strip_jitter(strip_x, spread_y, None, "x")                     # panel unknown


@pytest.mark.parametrize("per_call", [True, False])
def test_seeded_jitter_is_tier3(small_index_dir, tmp_path, per_call):
    root = tmp_path / "proj"
    (root / "PMC1").mkdir(parents=True)
    _strip_plot(root / "PMC1" / "fig.pdf", jitter_seed=123, per_call=per_call)
    out = tmp_path / "run"
    fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                exts={".pdf"}, log=lambda *a: None)
    hits = _hits(out)
    assert hits, "the jitter draws should still be found"
    assert all(h["tier"] == 3 and h["role_hint"] == "jitter" for h in hits)
    assert all(h["bbox"] for h in hits)                       # page extent kept for the review anchor


def test_seeded_values_in_a_strip_plot_still_count(small_index_dir, tmp_path):
    root = tmp_path / "proj"
    (root / "PMC2").mkdir(parents=True)
    _strip_plot(root / "PMC2" / "fig.pdf", data_seed=42)
    out = tmp_path / "run"
    fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                exts={".pdf"}, log=lambda *a: None)
    hits = _hits(out)
    good = [h for h in hits if h["tier"] <= 2]
    assert good and all(h["axis"] == "y" and h["seed"] == 42 and h["role_hint"] != "jitter" for h in good)
    assert all(h["bbox"] for h in good)


# --- the post-match block rule (rngdetect/match/jitter.py), 2026-11-18 -----------------------------

from rngdetect.match.jitter import block_is_jitter, settle_jitter_blocks  # noqa: E402
from rngdetect.sources.common import Family, Marker, sequences_from_family  # noqa: E402


def test_block_rule():
    r = np.random.default_rng(5)
    strip = 100 + 20 * r.random(40)                       # a 20-unit jitter strip ...
    values = r.gamma(5, 30, 40)                           # ... beside data spread over ~300
    assert block_is_jitter("numpy_legacy:uniform", strip, values)
    assert block_is_jitter("r_mt:uniform:w1", strip, values)
    assert not block_is_jitter("numpy_legacy:normal:even", strip, values)       # jitter is uniform
    assert not block_is_jitter("numpy_legacy:uniform", values, strip)           # the wide axis is data
    assert not block_is_jitter("numpy_legacy:uniform", strip, np.arange(40.0) * 9)   # noise on a time axis
    assert not block_is_jitter("numpy_legacy:uniform", strip[:5], values[:5])   # too few points


def _hit(axis, seed=1, role="jitter", tier=3, scope="family", gen="numpy_legacy:uniform", flagged=True):
    return {"file": "f.pdf", "locator": "page 1", "family": "p1-fam0", "axis": axis, "scope": scope,
            "seed": seed, "generator": gen, "role_hint": role, "tier": tier,
            "extra": {"jitter_block": {"tier": 1, "role": "data"}} if flagged else {}}


def test_settle_restores_a_block_whose_other_axis_matched():
    hits = [_hit("x"), _hit("y", role="data", tier=1, flagged=False)]     # both coordinates drawn
    assert settle_jitter_blocks(hits)["restored"] == 1
    assert hits[0]["tier"] == 1 and hits[0]["role_hint"] == "data"
    hits = [_hit("x"), _hit("y", seed=2, role="data", tier=1, flagged=False)]   # another seed: jitter stays
    assert settle_jitter_blocks(hits)["restored"] == 0 and hits[0]["tier"] == 3


def test_settle_joins_the_last_blocks_of_a_jittered_sequence():
    hits = [_hit("x"), _hit("x"), _hit("x", role="data", tier=2, flagged=False)]
    assert settle_jitter_blocks(hits)["joined"] == 1
    assert hits[2]["tier"] == 3 and hits[2]["role_hint"] == "jitter"
    hits = [_hit("x"), _hit("x", role="data", tier=2, flagged=False), _hit("x", role="data", tier=2, flagged=False)]
    assert settle_jitter_blocks(hits)["joined"] == 0                    # a minority does not decide


def test_a_strip_family_has_no_data_clusters():
    """The clusters of a family that is one jitter strip are not re-tested on their own (15 of the
    150 audited plot-jitter artefacts came back as data that way)."""
    r = np.random.default_rng(3)
    markers = [Marker(100 + 20 * r.random(), 20 + 160 * r.random(), i, (i % 2,)) for i in range(60)]
    fam = Family(("dot",), markers, panel=(0, 0, 300, 200))
    seqs = sequences_from_family(fam, "pdf_vector", "f.pdf", "page 1", "p1-fam0", 1e-3, True)
    x = [s for s in seqs if s.provenance.axis == "x"]
    assert x and all(s.role_hint == "jitter" for s in x)
    assert all(len(s.provenance.extra["other_axis"]) == len(s.values) for s in seqs)


def _figure(path, xs, ys, size, ticks=True):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=size)
    ax.scatter(xs, ys, s=8)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(path)
    plt.close(fig)


def _run(small_index_dir, tmp_path, name, draw):
    root = tmp_path / "proj"
    (root / name).mkdir(parents=True)
    draw(root / name / "fig.pdf")
    out = tmp_path / "run"
    fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                exts={".pdf"}, log=lambda *a: None)
    return _hits(out)


def test_one_wide_jitter_strip_is_tier3(small_index_dir, tmp_path):
    """One category, its jitter filling most of a narrow panel, no tick labels (most of the 163
    missed papers had none on either axis): neither the tick-label signal nor the strip rule (the
    strip is not narrow within its panel) can see it; the block rule can."""
    def draw(p):
        np.random.seed(7)
        jit = np.random.uniform(-0.4, 0.4, 60)
        ys = np.random.default_rng(987654).gamma(5, 2, 60)
        _figure(p, jit, ys, (2, 5), ticks=False)
    hits = _run(small_index_dir, tmp_path, "PMC3", draw)
    mine = [h for h in hits if h["seed"] == 7]
    assert mine and all(h["tier"] == 3 and h["role_hint"] == "jitter" for h in mine)


def test_uniform_noise_on_a_time_axis_still_counts(small_index_dir, tmp_path):
    """A constant level plus uniform noise, plotted against time, is generated data, not jitter."""
    def draw(p):
        np.random.seed(9)
        _figure(p, np.arange(60.0), 1.0 + 0.05 * np.random.uniform(0, 1, 60), (6, 3))
    hits = _run(small_index_dir, tmp_path, "PMC4", draw)
    assert [h for h in hits if h["seed"] == 9 and h["tier"] <= 2 and h["role_hint"] != "jitter"]


def test_points_drawn_in_a_rectangle_still_count(small_index_dir, tmp_path):
    """x = x0 + w*rand and y = y0 + h*rand from one stream: the narrow x side looks like a jitter
    strip, but the y side matched the same seed, so both are generated values."""
    def draw(p):
        np.random.seed(11)
        xs = np.random.uniform(10, 12, 40)
        ys = np.random.uniform(0, 30, 40)
        _figure(p, xs, ys, (4, 4))
    hits = _run(small_index_dir, tmp_path, "PMC5", draw)
    mine = [h for h in hits if h["seed"] == 11]
    assert {h["axis"] for h in mine} == {"x", "y"}
    assert all(h["tier"] <= 2 and h["role_hint"] != "jitter" for h in mine)
