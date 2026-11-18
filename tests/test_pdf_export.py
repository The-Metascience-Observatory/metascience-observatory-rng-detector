"""PDF screen hits as workbench paper folders (`export-workbench --europepmc RUN --pmc-pdfs PDFS_RUN`).

An article that is only in the PMC open-access bucket (not in the table corpus) is screened by
`rngdetect pmc-pdfs` against a local file:// bucket, then exported: its XML comes from the bucket,
the screened PDF is saved permanently in the paper folder (same MD5), and the plotted values become
a figure finding anchored by page and box. A jitter-only article makes no folder.

Skipped unless the toolkit is importable: PYTHONPATH=<toolkit>/src:<this checkout>.
"""

import csv
import gzip
import hashlib
import json

import numpy as np
import pytest

tk = pytest.importorskip("forensic_metascience_ai_toolkit.core.prompts")

from test_europepmc import _write_shard
from test_europepmc_export import _article_with_doi
from test_plot_artefacts import _strip_plot

from rngdetect.corpus import europepmc, pmc_pdfs
from rngdetect.match import evidence
from rngdetect.report import workbench


@pytest.fixture(autouse=True)
def _restore_margin():
    old = evidence.MARGIN_BITS
    yield
    evidence.set_margin(old)


def _scatter(path):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    np.random.seed(42)
    xs = np.random.normal(0, 1, 60)
    ys = np.random.normal(0, 1, 60)
    fig, ax = plt.subplots()
    ax.scatter(xs, ys, s=8)
    fig.savefig(path)
    plt.close(fig)


@pytest.fixture
def screened(tmp_path, small_index_dir, monkeypatch):
    mirror, b = tmp_path / "mirror", tmp_path / "bucket"
    inv = mirror / "_inventory" / "2026-01-01"
    inv.mkdir(parents=True)
    (b / "metadata").mkdir(parents=True)
    with gzip.open(inv / "a.csv.gz", "wt") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        for k in ("PMC77.1", "PMC78.1"):
            w.writerow(["pmc-oa-opendata", f"metadata/{k}.json", "2026-01-01T00:00:00.000Z", "x"])
    for k, draw in (("PMC77.1", _scatter), ("PMC78.1", lambda p: _strip_plot(p, jitter_seed=123))):
        (b / k).mkdir()
        draw(b / k / f"{k}.pdf")
        xml = _article_with_doi(k.split(".")[0], "<p>Results.</p>", doi=f"10.1234/{k.lower()}").encode()
        (b / k / f"{k}.xml").write_bytes(xml)
        md = lambda p: hashlib.md5(p.read_bytes()).hexdigest()  # noqa: E731
        (b / "metadata" / f"{k}.json").write_text(json.dumps({
            "pmcid": k.split(".")[0], "is_historical_ocr": False,
            "pdf_url": f"s3://pmc-oa-opendata/{k}/{k}.pdf?md5={md(b / k / f'{k}.pdf')}",
            "xml_url": f"s3://pmc-oa-opendata/{k}/{k}.xml?md5={md(b / k / f'{k}.xml')}"}))
    monkeypatch.setenv("RNGDETECT_PDF_BUCKET", b.as_uri())
    monkeypatch.setattr(pmc_pdfs, "MIRROR", mirror)
    pdfs = tmp_path / "pdfs_run"
    pmc_pdfs.run(pdfs, fraction=1.0, jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                 mirror=mirror, spool=tmp_path / "spool", log=lambda *a: None)
    corpus = tmp_path / "corpus"                     # a table corpus without these articles
    corpus.mkdir()
    _write_shard(corpus / "PMC1_PMC1.xml.gz", [_article_with_doi("PMC1", "<p>x</p>", doi=None)])
    tables = tmp_path / "tables_run"
    europepmc.run(tables, corpus, jobs=1, index_dir=small_index_dir, margin=30.0, gpu=False, nice=0,
                  log=lambda *a: None)
    return {"pdfs": pdfs, "tables": tables, "corpus": corpus, "bucket": b, "tmp": tmp_path}


def test_pdf_hits_export_with_saved_pdf_and_page_anchor(screened):
    project = screened["tmp"] / "project"
    rep = workbench.export_europepmc(screened["tables"], project, corpus=screened["corpus"], jobs=1,
                                     pdf_runs=[screened["pdfs"]], table_hits=False, log=lambda *a: None)
    assert rep["n_from_bucket"] == 1 and rep["n_pdf_findings"] >= 1
    slugs = [p["slug"] for p in rep["papers"]]
    assert slugs == ["10.1234--pmc77.1"]                     # the jitter-only article makes no folder
    folder = project / slugs[0]
    pdf = folder / f"{slugs[0]}.pdf"
    src = screened["bucket"] / "PMC77.1" / "PMC77.1.pdf"
    assert hashlib.md5(pdf.read_bytes()).hexdigest() == hashlib.md5(src.read_bytes()).hexdigest()
    srcj = json.loads((folder / f"{slugs[0]}.pdf_source.json").read_text())
    assert srcj["source"] == "pmc_oa_opendata" and srcj["md5"]
    prov = json.loads((folder / f"{slugs[0]}.provenance.json").read_text())
    assert prov["source"] == "pmc_oa_opendata"
    doc = json.loads((folder / workbench.RUN_DIR_NAME / "findings.v2.json").read_text())
    figs = [r for r in doc["findings"] if r["inputs"].get("page") == 1]
    assert figs and all(r["inputs"]["seed"] == 42 for r in figs)
    anc = [a for r in figs for a in r["anchors"]]
    assert anc and all(a["kind"] == "page_bbox" and a["file"] == pdf.name and len(a["bbox"]) == 4 for a in anc)
    # Plotted positions are not printed to a fixed number of digits, so the kit's "reproduced to the
    # printed digit" test cannot pass for figures; every value must still be within the fit tolerance.
    kit = (folder / workbench.RUN_DIR_NAME / "replay" / "README.md").read_text()
    assert (folder / workbench.RUN_DIR_NAME / "replay" / "replay.py").exists()
    assert "within the screen's fit tolerance" in kit


def test_pdf_hits_for_a_paper_in_another_project_are_merged_not_duplicated(screened, monkeypatch):
    """--merge-into: an article with a folder in the main project gets no second folder; PDF hits that
    repeat its findings are dropped, new ones are added to that folder's run."""
    import importlib.util
    import shutil
    from types import SimpleNamespace
    from rngdetect.report import merge
    spec = importlib.util.spec_from_file_location("auto_export", workbench.Path(__file__).parent.parent / "scripts" / "auto_export.py")
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)
    tmp = screened["tmp"]
    main = tmp / "main_project"
    workbench.export_europepmc(screened["tables"], main, corpus=screened["corpus"], jobs=1,
                               pdf_runs=[screened["pdfs"]], table_hits=False, log=lambda *a: None)
    folder = main / "10.1234--pmc77.1"
    grouped = main / "likely_innocent" / folder.name               # a triaged paper, moved into a group
    grouped.parent.mkdir()
    shutil.move(folder, grouped)
    a = SimpleNamespace(merge_into=str(main), pdf_runs=[str(screened["pdfs"])], europepmc=str(screened["tables"]),
                        state=str(tmp / "state.json"), no_push=True)
    state = {"exported": {}, "failed": {}, "not_exported": {}}
    # 1. the same matches: covered, nothing written
    before = (grouped / workbench.RUN_DIR_NAME / "findings.v2.json").read_text()
    assert ae.merge_existing(["PMC77", "PMC99"], {"PMC77": 5}, a, state) == ["PMC99"]
    assert state["exported"]["PMC77"] == 5
    assert (grouped / workbench.RUN_DIR_NAME / "findings.v2.json").read_text() == before
    # 2. the folder's findings came from another source: the PDF findings are new and get merged in
    doc = json.loads(before)
    n = len(doc["findings"])
    doc["findings"] = []
    (grouped / workbench.RUN_DIR_NAME / "findings.v2.json").write_text(json.dumps(doc))
    (grouped / f"{grouped.name}.pdf").unlink()
    shutil.rmtree(grouped / workbench.RUN_DIR_NAME / "replay")
    assert ae.merge_existing(["PMC77"], {"PMC77": 6}, a, state) == []
    merged = json.loads((grouped / workbench.RUN_DIR_NAME / "findings.v2.json").read_text())
    assert len(merged["findings"]) == n and all(f["inputs"].get("page") == 1 for f in merged["findings"])
    assert (grouped / f"{grouped.name}.pdf").exists()
    assert (grouped / workbench.RUN_DIR_NAME / "replay" / "pdf" / "replay.py").exists()
    assert not (main / "10.1234--pmc77.1").exists()                 # no second folder at the top level
    log = [json.loads(l) for l in (tmp / "state.merges.jsonl").read_text().splitlines()]
    assert [r["status"] for r in log] == ["covered", "merged"]
    assert merge.folders_by_pmcid(main) == {"PMC77": grouped}
