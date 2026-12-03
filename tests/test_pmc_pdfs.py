"""Phase 3a: streamed PMC PDFs (rngdetect pmc-pdfs), against a local file:// bucket."""

import csv
import gzip
import hashlib
import json

import numpy as np
import pytest

from rngdetect.corpus import pmc_pdfs
from rngdetect.match import evidence


@pytest.fixture(autouse=True)
def _restore_margin():
    old = evidence.MARGIN_BITS
    yield
    evidence.set_margin(old)


def _plot(path, seeded: bool):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    if seeded:
        np.random.seed(123)
        for i, c in enumerate((0.6, 0.7, 0.8)):
            ax.scatter(np.random.normal(c, 0.05, 40), np.full(40, i) + np.random.uniform(-0.25, 0.25, 40), s=8)
    else:
        g = np.random.default_rng(424242)
        for i in range(3):
            ax.scatter(g.gamma(5, 0.1, 40), np.full(40, i) + g.uniform(-0.25, 0.25, 40), s=8)
    fig.savefig(path)
    plt.close(fig)


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    """A mirror inventory and a bucket folder: PMC1 (v1 and v2, seeded plot in v2), PMC2 (unseeded plot),
    PMC3 (historical OCR scan), PMC4 (metadata says PDF, file missing), PMC5 (no PDF)."""
    mirror, b = tmp_path / "mirror", tmp_path / "bucket"
    inv = mirror / "_inventory" / "2026-01-01"
    inv.mkdir(parents=True)
    (b / "metadata").mkdir(parents=True)
    keys = ["PMC1.1", "PMC1.2", "PMC2.1", "PMC3.1", "PMC4.1", "PMC5.1"]
    with gzip.open(inv / "a.csv.gz", "wt") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        for k in keys:
            w.writerow(["pmc-oa-opendata", f"metadata/{k}.json", "2026-01-01T00:00:00.000Z", "x"])
    for k in keys:
        meta = {"pmcid": k.split(".")[0], "is_historical_ocr": k == "PMC3.1"}
        if k in ("PMC1.2", "PMC2.1", "PMC4.1", "PMC1.1"):
            pdf = b / k / f"{k}.pdf"
            pdf.parent.mkdir(parents=True)
            if k != "PMC4.1":
                _plot(pdf, seeded=k == "PMC1.2")
                md5 = hashlib.md5(pdf.read_bytes()).hexdigest()
            else:
                md5 = "0" * 32
            meta["pdf_url"] = f"s3://pmc-oa-opendata/{k}/{k}.pdf?md5={md5}"
        (b / "metadata" / f"{k}.json").write_text(json.dumps(meta))
    (b / "PMC4.1" / "PMC4.1.pdf").unlink(missing_ok=True)
    monkeypatch.setenv("RNGDETECT_PDF_BUCKET", b.as_uri())
    return mirror


def test_sample_is_deterministic_and_nested():
    ids = [f"PMC{i}" for i in range(20000)]
    a = {i for i in ids if pmc_pdfs.in_sample(i, 0.01)}
    b = {i for i in ids if pmc_pdfs.in_sample(i, 0.05)}
    assert 120 < len(a) < 280 and a <= b


def test_streams_screens_and_deletes(bucket, small_index_dir, tmp_path):
    out, spool = tmp_path / "run", tmp_path / "spool"
    tot = pmc_pdfs.run(out, fraction=1.0, jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                       mirror=bucket, spool=spool, unit_articles=3, log=lambda *a: None)
    assert (out / "articles.txt").read_text().split() == ["PMC1.2", "PMC2.1", "PMC3.1", "PMC4.1", "PMC5.1"]
    assert tot["shards"] == 2 and tot["errors"] == 0
    hits = [json.loads(l) for f in sorted((out / "pdfs").glob("*.jsonl")) for l in f.read_text().splitlines()]
    assert hits and {h["context"]["pmcid"] for h in hits} == {"PMC1.2"}
    assert all(h["context"]["file"].endswith("/PMC1.2/PMC1.2.pdf") and h["context"]["pdf_md5"] for h in hits)
    assert 123 in {h["seed"] for h in hits}
    st = {}
    for f in (out / "pdfs").glob("*.stats.json"):
        for r in json.loads(f.read_text())["per_article"]:
            st[r["pmcid"]] = r["status"]
    assert st["PMC1.2"] == st["PMC2.1"] == "fetched" and st["PMC3.1"] == "skipped_ocr_scan"
    assert st["PMC5.1"] == "no_pdf" and st["PMC4.1"].startswith("fetch_error")
    assert not spool.exists() or not any(spool.rglob("*.pdf"))           # nothing left in the spool
    kept = sorted(p.name for p in (out / "hit_pdfs").glob("*.pdf"))
    assert kept == ["PMC1.2.pdf"]                                          # only the article with a hit
    want = json.loads((bucket.parent / "bucket" / "metadata" / "PMC1.2.json").read_text())["pdf_url"]
    assert hashlib.md5((out / "hit_pdfs" / "PMC1.2.pdf").read_bytes()).hexdigest() == want.rsplit("=", 1)[1]


def test_saves_values_for_reuse_scans(bucket, small_index_dir, tmp_path):
    """Every extracted sequence goes to <run>/values/<unit>.parquet; a re-plotted copy shares key_affine."""
    import duckdb
    out = tmp_path / "run"
    pmc_pdfs.run(out, fraction=1.0, jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                 mirror=bucket, spool=tmp_path / "spool", unit_articles=3, log=lambda *a: None)
    files = sorted((out / "values").glob("*.parquet"))
    assert files and not list((out / "values").glob("*.tmp"))
    t = duckdb.sql(f"SELECT pmcid, kind, n, matched, key_affine, len(values) AS lv FROM '{out}/values/*.parquet'").fetchall()
    assert {r[0] for r in t} == {"PMC1.2", "PMC2.1"} and all(r[2] == r[5] for r in t)
    assert any(r[3] for r in t) and all(r[1] == "pdf_vector" for r in t)


def test_value_keys_are_affine_and_order_aware():
    from rngdetect.corpus.value_store import keys
    v = np.random.default_rng(1).normal(size=30)
    k, k2 = keys(v, 1e-6), keys(3.5 - 2.0 * v, 1e-3)        # rescaled, shifted, flipped
    assert k["key_affine"] == k2["key_affine"] and k["key_sorted"] == k2["key_sorted"]
    assert k["key_exact"] != k2["key_exact"]
    k3 = keys(v[::-1].copy(), 1e-6)
    assert k3["key_affine"] != k["key_affine"] and k3["key_sorted"] == k["key_sorted"]
    assert keys(np.ones(5), 0.01)["key_affine"] is None
