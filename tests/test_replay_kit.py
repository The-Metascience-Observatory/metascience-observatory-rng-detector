"""Replay kit: standalone code per generator variant reproduces the matched values, checked."""

import csv
import shutil
import subprocess

import numpy as np
import pytest

from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.report.replay_kit import PY_FAMILIES, _decimals, _snap, write_kit


def _hit(name, seed, offset, n, a, b, decimals, file, k=0):
    spec = SPEC_BY_NAME[name]
    draws = generate(spec, seed, offset + n)[offset:offset + n]
    gen = a + b * draws
    obs = np.round(gen, decimals)
    return {"generator": name, "seed": seed, "offset": offset, "n": n, "obs_start": 0, "obs_end": n,
            "a": a + 1e-7, "b": b * (1 + 1e-9),          # a fit is never exactly round
            "observed": obs.tolist(), "generated": gen.tolist(), "kind": "ordered", "tier": 1,
            "axis": "column", "family": f"col{k}", "file": str(file), "locator": f"sheet col {k}",
            "source_kind": "tabular", "context": {"sheet": "S", "file": "x.xlsx"},
            "max_abs_resid": 1e-3, "extra": {"clipped_indices": []}}


def test_decimals_and_snap():
    assert _decimals(1202.18) == 2 and _decimals(851.0) == 0 and _decimals(1e-05) == 5
    u = np.random.RandomState(5489).random_sample(20)
    obs = np.round(750 + 1500 * u, 2)
    a, b, d, excess = _snap(749.9993, 1500.0012, u, obs, np.full(20, 0.005 * (1 + 1e-9)), np.ones(20, bool))
    assert (a, b, d, excess) == (750, 1500, 0, None)


PY_SPECS = sorted(n for n, s in SPEC_BY_NAME.items() if s.generator in PY_FAMILIES)


def test_every_python_variant_replays(tmp_path):
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True)
    results, rows = [], []
    for k, name in enumerate(PY_SPECS):
        h = _hit(name, 42 + k, 37, 25, 10.0 + k, 2.5, 3, paper / f"f{k}.xlsx", k)
        results.append({"file": h["file"], "hits": [h]})
        rows.append({"slug": name, "computed": {"blocks": [{}]}})
    doc = {"findings": rows}
    kit = write_kit(paper, results, doc)
    assert kit["translation_ok"] is True
    assert kit["python"]["exit"] == 0, kit["python"]
    assert kit["python"]["reproduced"] == kit["python"]["claimed"] == 25 * len(PY_SPECS)
    assert kit["all_reproduced"] is True
    b = doc["findings"][0]["computed"]["blocks"][0]
    assert b["replay_params"]["a"] == 10.0 and b["replay_params"]["b"] == 2.5
    assert doc["findings"][0]["computed"]["replay_kit"]["all_reproduced"] is True
    with open(paper / "forensic_review_rng/replay/compare.csv") as f:
        r = next(csv.DictReader(f))
    assert set(r) >= {"published", "generated", "diff"} and "match" not in r
    assert "rngdetect" not in (paper / "forensic_review_rng/replay/replay.py").read_text().split('"""', 2)[2]


def test_a_wrong_value_fails_the_replay(tmp_path):
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True)
    h = _hit("numpy_legacy:uniform", 5489, 0, 30, 1.0, 9.0, 2, paper / "f.xlsx")
    h["observed"][3] += 0.5
    doc = {"findings": [{"slug": "x", "computed": {"blocks": [{}]}}]}
    kit = write_kit(paper, [{"file": h["file"], "hits": [h]}], doc)
    assert kit["python"]["exit"] == 1 and kit["all_reproduced"] is False


@pytest.mark.skipif(not shutil.which("octave"), reason="no octave")
def test_matlab_replay_for_the_default_stream(tmp_path):
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True)
    h = _hit("numpy_legacy:uniform", 5489, 350, 14, 750.0, 1500.0, 2, paper / "f.xlsx")
    doc = {"findings": [{"slug": "x", "computed": {"blocks": [{}]}}]}
    kit = write_kit(paper, [{"file": h["file"], "hits": [h]}], doc)
    assert kit["octave"]["exit"] == 0 and kit["octave"]["reproduced"] == 14


@pytest.mark.skipif(not shutil.which("Rscript"), reason="no R")
def test_r_streams_replay_in_r(tmp_path):
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True)
    results, rows = [], []
    for k, name in enumerate(["r_mt:uniform", "r_mt:normal:even", "r_mt:normal:odd"]):
        h = _hit(name, 123 + k, 11, 20, 3.0, 0.5, 3, paper / f"f{k}.xlsx", k)
        results.append({"file": h["file"], "hits": [h]})
        rows.append({"slug": name, "computed": {"blocks": [{}]}})
    kit = write_kit(paper, results, {"findings": rows})
    assert kit["r"]["exit"] == 0 and kit["r"]["reproduced"] == 60
    py = subprocess.run(["python3", "replay.py"], cwd=paper / "forensic_review_rng/replay", capture_output=True, text=True)
    assert py.returncode == 0                     # nothing to replay in Python is not a failure
    with open(paper / "forensic_review_rng/replay/compare.csv") as f:   # written by replay.R
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 and all(r["generated"] for r in rows)
    assert all(abs(float(r["published"]) - float(r["generated"])) <= 5e-4 for r in rows)


def _sigfig(x, k):
    return float(f"{x:.{k}g}")


def test_significant_figures_newlines_and_unlisted_outliers(tmp_path):
    """Corpus cases: a column printed to 5 significant figures (0.74406 next to 4.0968), a column
    name with a line break, and a block whose fit left out values without listing them."""
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True)
    h = _hit("numpy_legacy:uniform", 5489, 0, 12, 0.125, 4.875, 6, paper / "f.xlsx")
    h["observed"] = [_sigfig(v, 5) for v in h["generated"]]
    h["family"] = "Aspect ratio\nof the rods"
    g = _hit("numpy_legacy:normal:even", 7, 0, 12, 50.0, 10.0, 2, paper / "g.xlsx", 1)
    g["observed"][3] += 7.0; g["observed"][8] -= 5.0          # two values the fit left out
    g["n"] = 10                                                # ... without listing them as clipped
    rows = [{"slug": "a", "computed": {"blocks": [{}]}}, {"slug": "b", "computed": {"blocks": [{}]}}]
    kit = write_kit(paper, [{"file": h["file"], "hits": [h]}, {"file": g["file"], "hits": [g]}], {"findings": rows})
    assert kit["python"]["exit"] == 0, kit["python"]
    assert kit["python"]["reproduced"] == kit["python"]["claimed"] == 22   # 12 + 10; 2 unclaimed
    src = (paper / "forensic_review_rng/replay/replay.py").read_text()
    assert "Aspect ratio of the rods" in src and "0.125 + 4.875" in src
