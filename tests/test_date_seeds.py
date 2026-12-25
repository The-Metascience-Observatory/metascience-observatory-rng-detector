"""Date seeds: an optional second index, searched only when a command is given --date-seeds."""

import numpy as np
import pytest

from rngdetect import config
from rngdetect.cli import main
from rngdetect.generators import SPEC_BY_NAME
from rngdetect.generators.seeds import date_seeds, default_seeds
from rngdetect.index.build import build_index
from rngdetect.screen import screen_file


def test_date_seed_list():
    s = date_seeds()
    assert len(s) == len(set(s)) == 2 * 2922          # every day of 2020-2027, two spellings
    for seed in (20241231, 20250817, 20260101, 250817):
        assert seed in s
    assert not set(s) & set(default_seeds())           # nothing the main index already holds
    assert 20191231 not in s and 20280101 not in s
    assert len(date_seeds(2026, 2026)) == 2 * 365


def test_date_streams_exist():
    for name in config.DATE_SEED_STREAMS:
        assert name in SPEC_BY_NAME


@pytest.fixture(scope="module")
def date_index(tmp_path_factory):
    d = tmp_path_factory.mktemp("index_dates")
    specs = [SPEC_BY_NAME[n] for n in config.DATE_SEED_STREAMS if not n.startswith("r_mt")]   # no R at test time
    build_index(d, seeds=date_seeds(2025, 2025)[400:560], raw_length=2000, fp_length=2000, jobs=1, specs=specs,
                log=lambda *a: None)
    return d


def _column(tmp_path):
    """40 made-up values from a date seed."""
    z = np.random.default_rng(20250817).standard_normal(40)
    f = tmp_path / "column.csv"
    f.write_text("value\n" + "\n".join(f"{v:.5f}" for v in 5.0 + 0.4 * z) + "\n")
    return f


def test_main_index_misses_date_index_finds(tmp_path, small_index_dir, date_index):
    f = _column(tmp_path)
    assert screen_file(f, small_index_dir)["hits"] == []
    hits = screen_file(f, date_index)["hits"]
    assert hits and hits[0]["seed"] == 20250817 and hits[0]["generator"].startswith("numpy_pcg64")


def test_screen_flag_off_by_default(tmp_path, small_index_dir, date_index, monkeypatch, capsys):
    f = _column(tmp_path)
    monkeypatch.setenv("RNGDETECT_DATE_INDEX", str(date_index))
    main(["screen", str(f), "--index", str(small_index_dir)])
    out = capsys.readouterr().out
    assert "date seeds:" not in out and "20250817" not in out
    main(["screen", str(f), "--index", str(small_index_dir), "--date-seeds"])
    out = capsys.readouterr().out
    assert "date seeds:" in out and "20250817" in out


def test_screen_flag_with_out_dir(tmp_path, small_index_dir, date_index, monkeypatch):
    import json
    f = _column(tmp_path)
    monkeypatch.setenv("RNGDETECT_DATE_INDEX", str(date_index))
    out = tmp_path / "run"
    main(["screen", str(f), "--index", str(small_index_dir), "--out", str(out), "--jobs", "1", "--date-seeds"])
    main_res = [json.loads(p.read_text()) for p in out.glob("*.json")]
    date_res = [json.loads(p.read_text()) for p in (out / "date_seeds").glob("*.json")]
    assert len(main_res) == 1 and main_res[0]["hits"] == []
    assert len(date_res) == 1 and date_res[0]["hits"][0]["seed"] == 20250817


def test_flag_without_index_says_how_to_build(tmp_path, small_index_dir, monkeypatch):
    monkeypatch.setenv("RNGDETECT_DATE_INDEX", str(tmp_path / "missing"))
    with pytest.raises(SystemExit) as e:
        main(["screen", str(_column(tmp_path)), "--index", str(small_index_dir), "--date-seeds"])
    assert "build-index --date-seeds" in str(e.value)
