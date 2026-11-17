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
