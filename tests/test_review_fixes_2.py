"""Regressions from the 2026-11-19 code review."""

import json

import numpy as np
import pytest

from rngdetect.corpus import pmc_pdfs
from rngdetect.index.gpu_lookup import prepare, prepare_fraction
from rngdetect.index.lookup import StreamIndex, key_ranges
from rngdetect.sources.pdf_axes import _parse


def test_tick_label_with_thousands_comma():
    assert _parse("1,000") == 1000.0 and _parse("12,500") == 12500.0 and _parse("−1,234.5") == -1234.5
    assert _parse("0,5") == 0.5 and _parse("12,5") == 12.5          # a decimal comma
    assert _parse("50%") == 50.0 and _parse("1,00x") is None


def test_article_list_is_not_reused_for_another_selection(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "articles.txt").write_text("PMC1.1\n")
    assert pmc_pdfs.article_list(out, tmp_path, fraction=0.5) == ["PMC1.1"]      # an old list: selection recorded
    assert json.loads((out / "articles.json").read_text())["fraction"] == 0.5
    assert pmc_pdfs.article_list(out, tmp_path, fraction=0.5) == ["PMC1.1"]
    with pytest.raises(ValueError, match="another --out"):
        pmc_pdfs.article_list(out, tmp_path, fraction=1.0)
    with pytest.raises(ValueError, match="another --out"):
        pmc_pdfs.article_list(out, tmp_path, pmcids={"PMC1"})


def test_oversize_object_is_not_kept(tmp_path, monkeypatch):
    b = tmp_path / "bucket"
    (b / "metadata").mkdir(parents=True)
    (b / "PMC7.1").mkdir()
    (b / "PMC7.1" / "PMC7.1.pdf").write_bytes(b"%PDF" + b"x" * 5000)
    (b / "metadata" / "PMC7.1.json").write_text(json.dumps({"pdf_url": "s3://pmc-oa-opendata/PMC7.1/PMC7.1.pdf"}))
    monkeypatch.setenv("RNGDETECT_PDF_BUCKET", b.as_uri())
    monkeypatch.setattr(pmc_pdfs, "MAX_PDF_BYTES", 1000)
    rec = pmc_pdfs.fetch("PMC7.1", tmp_path)
    assert rec["status"].startswith("skipped_over_") and "path" not in rec and "fetch_seconds" in rec
    assert not list(tmp_path.glob("*.pdf"))
    monkeypatch.setattr(pmc_pdfs, "MAX_PDF_BYTES", 10_000)
    assert pmc_pdfs.fetch("PMC7.1", tmp_path)["status"] == "fetched"


def test_key_ranges_serve_both_lookups():
    g = np.random.default_rng(5)
    fine, coarse = g.normal(size=40), np.round(g.normal(size=40), 1)
    for v, prec in ((fine, 1e-9), (coarse, 0.05), (np.ones(3), 1e-9), (np.zeros(20), 1e-9)):
        qlo, qhi, qw, usable = key_ranges(v, prec)
        assert usable == StreamIndex.usable_fraction(v, prec)
        prep, frac = prepare_fraction(v, prec)
        assert frac == usable and (prep is None) == (qlo is None) == (prepare(v, prec) is None)
        if prep is not None:
            assert np.array_equal(prep[0], qlo) and np.array_equal(prep[1], qhi) and np.array_equal(prep[2], qw)
            assert prep[3] >= 3 and prep[4] == len(v)
    assert StreamIndex.usable_fraction(fine, 1e-9) > 0.9 > 0.5 > StreamIndex.usable_fraction(coarse, 0.05)
