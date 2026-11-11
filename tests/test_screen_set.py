"""Screening a folder of papers: result names, the evidence margin, and the big-table caps."""

import json

import numpy as np

import rngdetect.screen as screen
from rngdetect import config
from rngdetect.match import evidence
from rngdetect.sources import registry, tabular


def _seeded_csv(path, seed=42, n=60):
    np.random.seed(seed)
    v = np.round(np.random.normal(50, 8, n), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,score\n" + "\n".join(f"{i},{x}" for i, x in enumerate(v)) + "\n")


def test_same_basename_in_two_folders_gets_two_results(small_index_dir, tmp_path):
    a, b = tmp_path / "paperA" / "Study 1 Data.csv", tmp_path / "paperB" / "Study 1 Data.csv"
    _seeded_csv(a, 42)
    _seeded_csv(b, 7)
    assert screen._safe_name(str(a)) != screen._safe_name(str(b))
    out = tmp_path / "run"
    screen._INDEX = None
    screen.screen_paths([str(tmp_path / "paperA"), str(tmp_path / "paperB")], out, jobs=1,
                        index_dir=small_index_dir, nice=0, log=lambda *x: None)
    res = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    assert len(res) == 2
    assert {r["file"] for r in res} == {str(a), str(b)}
    assert {h["seed"] for r in res for h in r["hits"] if h["tier"] == 1} == {42, 7}
    # a second pass skips both (resumable), it does not add files
    screen.screen_paths([str(tmp_path)], out, jobs=1, index_dir=small_index_dir, nice=0, log=lambda *x: None)
    assert len(list(out.glob("*.json"))) == 2


def test_margin_option_raises_the_bar(small_index_dir, tmp_path):
    p = tmp_path / "d.csv"
    _seeded_csv(p, 42, n=12)                # a short column: real, but modest evidence
    old = evidence.MARGIN_BITS
    try:
        screen._INDEX = None
        base = screen.screen_file(p, small_index_dir)
        bits = max(h["excess_bits"] for h in base["hits"])
        out = tmp_path / "run"
        screen.screen_paths([str(p)], out, jobs=1, index_dir=small_index_dir, nice=0, log=lambda *x: None,
                            margin=bits + 50)
        (res,) = [json.loads(f.read_text()) for f in out.glob("*.json")]
        assert base["hits"] and not res["hits"]
    finally:
        evidence.set_margin(old)


def test_row_sequences_are_capped_and_counted(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    m = np.round(rng.normal(0, 1, (300, 10)), 3)            # tall and wide: one row sequence per row
    p = tmp_path / "tall.csv"
    p.write_text("\n".join(",".join(map(str, r)) for r in m) + "\n")
    full = tabular.extract(p)
    assert sum(s.provenance.axis == "row" for s in full) == 300
    monkeypatch.setattr(config, "ROW_SEQS_PER_FILE", 50)
    tabular.ROWS_SKIPPED.clear()
    capped = registry.extract(p)
    assert sum(s.provenance.axis == "row" for s in capped) == 50
    assert sum(s.provenance.axis == "column" for s in capped) == sum(s.provenance.axis == "column" for s in full) == 10
    assert tabular.ROWS_SKIPPED == [(str(p), 250)]
    # the kept rows are the first ones
    assert [s.provenance.extra["cells"] for s in capped if s.provenance.axis == "row"][:2] == ["row 1", "row 2"]
