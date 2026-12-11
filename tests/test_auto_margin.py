"""--margin-bits auto: screen at 10 bits, then keep only hits that clear 10 + log2(N) over the whole set."""

import argparse
import json
import math

import numpy as np
import pytest

import rngdetect.screen as screen
from rngdetect import cli, config


def _hit(bits, native=False, tier=1, n=30):
    return {"excess_bits": bits, "tier": tier, "n": n, "extra": {"native_tier": ".csv"} if native else {}}


def test_auto_margin_bits():
    assert screen.auto_margin_bits(1) == 10.0
    assert screen.auto_margin_bits(0) == 10.0
    assert screen.auto_margin_bits(1024) == pytest.approx(20.0)


def test_apply_set_margin_moves_weak_hits_aside():
    res = [{"hits": [_hit(25), _hit(19), _hit(20.5, native=True), _hit(21.5, native=True)]}]
    kept, aside = screen.apply_set_margin(res, 20.0)
    assert (kept, aside) == (2, 2)
    assert sorted(h["excess_bits"] for h in res[0]["hits"]) == [21.5, 25]          # native needs 20 + 1
    assert sorted(h["excess_bits"] for h in res[0]["hits_below_margin"]) == [19, 20.5]
    assert res[0]["margin"]["bits"] == 20.0


def test_apply_set_margin_rejudges_earlier_filtering():
    """A resumed run counts more sequences; hits set aside before are judged again with the new N."""
    res = [{"hits": [_hit(25), _hit(19)]}]
    screen.apply_set_margin(res, 20.0)
    kept, aside = screen.apply_set_margin(res, 18.0)
    assert (kept, aside) == (2, 0) and "hits_below_margin" not in res[0]


def test_margin_arg():
    assert cli._margin_arg("auto") == "auto" and cli._margin_arg("AUTO") == "auto"
    assert cli._margin_arg("30") == 30.0
    with pytest.raises(argparse.ArgumentTypeError):
        cli._margin_arg("lots")


def _seeded_csv(path, seed=42, n=60):
    np.random.seed(seed)
    v = np.round(np.random.normal(50, 8, n), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,score\n" + "\n".join(f"{i},{x}" for i, x in enumerate(v)) + "\n")


def test_screen_paths_auto(small_index_dir, tmp_path):
    _seeded_csv(tmp_path / "paperA" / "data.csv", 42)
    _seeded_csv(tmp_path / "paperB" / "data.csv", 7)
    out = tmp_path / "run"
    screen._INDEX = None
    logs = []
    screen.screen_paths([str(tmp_path / "paperA"), str(tmp_path / "paperB")], out, jobs=1,
                        index_dir=small_index_dir, nice=0, log=logs.append, margin="auto")
    summary = json.loads((out / "margin.json").read_text())
    res = [json.loads(f.read_text()) for f in sorted(out.glob("*.csv.*.json"))]
    n = sum(r["n_sequences"] for r in res)
    assert summary["n_sequences_total"] == n and summary["bits"] == pytest.approx(10 + math.log2(n), abs=1e-3)
    assert all(r["margin"]["bits"] == summary["bits"] for r in res)
    assert all(h["excess_bits"] >= summary["bits"] for r in res for h in r["hits"])
    assert summary["hits_kept"] >= 2          # both seeded columns are far above any set margin here
    assert any(l.startswith("auto margin:") for l in logs)
    from rngdetect.match import evidence
    assert evidence.MARGIN_BITS == 10.0       # the process margin is left as it was
