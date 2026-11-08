"""screen_file -> JSON hits -> reproduction script, on a seeded figure and a real-data figure."""

import json

import numpy as np
import pytest

import rngdetect.screen as screen
from rngdetect.report.replay import comparison_table, replay_script
from rngdetect.report.summary import summarize


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    d = tmp_path_factory.mktemp("e2e")
    np.random.seed(123)
    fig, ax = plt.subplots()
    for i, c in enumerate((0.6, 0.7, 0.8)):
        ax.scatter(np.random.normal(c, 0.05, 40), np.full(40, i) + np.random.uniform(-0.25, 0.25, 40), s=8)
    ax.set_xlabel("AUC")
    fig.savefig(d / "fake.pdf")
    plt.close(fig)
    g = np.random.default_rng(424242)
    fig, ax = plt.subplots()
    for i in range(3):
        ax.scatter(g.gamma(5, 0.1, 40), np.full(40, i) + g.uniform(-0.25, 0.25, 40), s=8)
    fig.savefig(d / "real.pdf")
    plt.close(fig)
    return d


def test_screen_file_and_reports(pdfs, small_index_dir, tmp_path):
    screen._INDEX = None
    res = screen.screen_file(pdfs / "fake.pdf", small_index_dir)
    assert res["error"] is None
    hits = res["hits"]
    data_hits = [h for h in hits if h["role_hint"] == "data" and h["tier"] == 1]
    assert data_hits and all(h["seed"] == 123 for h in data_hits)
    assert {h["generator"] for h in data_hits} <= {"numpy_legacy:normal:even", "numpy_legacy:normal:odd"}
    assert sum(h["n"] for h in data_hits if h["scope"] == "family") >= 100
    calibrated = [h for h in data_hits if h["loc"] is not None]
    assert calibrated and any(abs(h["loc"] - 0.6) < 0.01 and abs(abs(h["scale"]) - 0.05) < 0.002 for h in calibrated)
    script = replay_script(hits)
    assert "np.random.seed(123)" in script and "np.random.normal(" in script
    assert "observed" in comparison_table(data_hits[0], 5)

    screen._INDEX = None
    res2 = screen.screen_file(pdfs / "real.pdf", small_index_dir)
    assert res2["error"] is None and [h for h in res2["hits"] if h["tier"] <= 2] == []

    (tmp_path / "a.json").write_text(json.dumps(res))
    (tmp_path / "b.json").write_text(json.dumps(res2))
    df = summarize(tmp_path)
    assert list(df["best_tier"])[0] == 1 and len(df) == 2
