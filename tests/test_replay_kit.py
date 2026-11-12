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


def _kit(tmp_path, hits):
    paper = tmp_path / "paper"
    (paper / "forensic_review_rng").mkdir(parents=True, exist_ok=True)
    rows = [{"slug": f"r{k}", "computed": {"blocks": [{}]}} for k in range(len(hits))]
    kit = write_kit(paper, [{"file": h["file"], "hits": [h]} for h in hits], {"findings": rows})
    return kit, paper / "forensic_review_rng/replay"


def test_float_noise_floor_rule_and_values_clipped_at_a_bound(tmp_path):
    """Corpus cases: spreadsheet float noise (8.959999999999997 for 8.96), whole numbers that are
    floor() of the draw, and Likert scores clipped to 1..5."""
    noisy = _hit("numpy_legacy:uniform", 5489, 0, 30, 8.4, 1.2, 2, tmp_path / "a.xlsx", 0)
    noisy["observed"] = [v + 3e-15 for v in noisy["observed"]]
    floor = _hit("numpy_legacy:uniform", 11, 5, 40, 1.0, 9.0, 0, tmp_path / "b.xlsx", 1)
    floor["observed"] = np.floor(np.asarray(floor["generated"])).tolist()
    likert = _hit("numpy_legacy:normal:even", 7, 0, 60, 3.0, 1.6, 0, tmp_path / "c.xlsx", 2)
    likert["observed"] = np.clip(np.round(likert["generated"]), 1, 5).tolist()
    kit, d = _kit(tmp_path, [noisy, floor, likert])
    assert kit["python"]["exit"] == 0, kit["python"]
    rows = list(csv.DictReader(open(d / "published_values.csv")))
    assert {r["rule"] for r in rows if r["block"] == "F2B1"} == {"floor"}
    held = [r for r in rows if r["block"] == "F3B1" and r["claimed"] == "0"]
    assert held and all("bound" in r["note"] for r in held)
    assert all(float(r["published"]) in (1.0, 5.0) for r in held)
    assert float(next(r for r in rows if r["block"] == "F1B1")["tolerance"]) > 1e-3   # 2 decimals, not 15


def test_values_past_the_printed_precision_but_within_the_screens_fit(tmp_path):
    h = _hit("numpy_legacy:uniform", 3, 0, 30, 100.0, 50.0, 2, tmp_path / "a.xlsx")
    h["observed"] = (np.asarray(h["observed"]) + np.where(np.arange(30) % 3 == 0, 0.012, 0.0)).tolist()
    kit, d = _kit(tmp_path, [h])
    assert kit["python"]["exit"] == 1 and kit["n_within_fit"] > 0, kit["python"]


@pytest.mark.skipif(not shutil.which("Rscript"), reason="no R")
def test_mixed_python_and_r_paper_writes_both_compare_files(tmp_path):
    py = _hit("numpy_legacy:uniform", 42, 0, 20, 1.0, 2.0, 3, tmp_path / "a.xlsx", 0)
    r = _hit("r_mt:uniform", 42, 0, 20, 1.0, 2.0, 3, tmp_path / "b.xlsx", 1)
    kit, d = _kit(tmp_path, [py, r])
    assert kit["all_reproduced"] is True, kit
    for name, block in (("compare.csv", "F1B1"), ("compare_R.csv", "F2B1")):
        rows = list(csv.DictReader(open(d / name)))
        assert len(rows) == 20 and {x["block"] for x in rows} == {block} and all(x["generated"] for x in rows)
