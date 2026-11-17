"""Europe PMC table hits as workbench paper folders (`export-workbench --europepmc`).

A two-article gzipped shard (plus the reviewer's wide table as a hit-free third article) is
screened with the small index, then exported: paper folders named the toolkit's way, the
article XML where `find_xml` looks, `metadata.json` read from the XML with no network, one
`rng_track` finding per (table, generator family, seed) whose `table_cell` anchors address
the toolkit's own table grid and are verified by value, and the HTML reviewer's verdict CSV
written as run-scoped reviews.

Skipped unless the toolkit (>= 1.101.0) is importable: PYTHONPATH=<toolkit>/src:<this checkout>.
"""

import csv
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

tk = pytest.importorskip("forensic_metascience_ai_toolkit.core.prompts")
if "rng_track" not in tk.PRODUCERS:
    pytest.skip("toolkit predates rng_track", allow_module_level=True)

from test_europepmc import _article, _table, _write_shard
from test_table_review import _wide_article

from rngdetect.corpus.europepmc import extract_articles, run
from rngdetect.match import gpu
from rngdetect.report import table_review, workbench
from rngdetect.sources.jats_tables import parse_cell

DOI = "10.1234/epmc.a"
DOI_SLUG = "10.1234--epmc.a"


def _seeded_tables():
    """Table 1: a 40-value seeded column (seed 7). Table 2: a wide table whose second body row is
    nine seeded draws (seed 7 again: same table id rule, different table). Table 3: a two-row
    <thead> over a 30-value seeded column (seed 11), for the header offset."""
    np.random.seed(7)
    col7 = np.random.normal(50, 10, 40)
    np.random.seed(7)
    row7 = np.random.normal(50, 10, 9)
    np.random.seed(11)
    col11 = np.random.normal(5, 1, 30)
    t1 = _table(["id", "x"], [[i, f"{v:.6f}"] for i, v in enumerate(col7)], label="Table 1")
    head = "".join(f"<th>c{j}</th>" for j in range(10))
    plain = ["<tr><td>r0</td>" + "".join(f"<td>{10 + j}.25</td>" for j in range(9)) + "</tr>"]
    seeded = ["<tr><td>r1</td>" + "".join(f"<td>{v:.6f}</td>" for v in row7) + "</tr>"]
    plain2 = ["<tr><td>r2</td>" + "".join(f"<td>{30 + j}.75</td>" for j in range(9)) + "</tr>"]
    t2 = (f'<table-wrap id="t2"><label>Table 2</label><caption><p>Wide</p></caption><table><thead><tr>{head}'
          f'</tr></thead><tbody>{"".join(plain + seeded + plain2)}</tbody></table>'
          '<table-wrap-foot><fn><p>Simulated inputs.</p></fn></table-wrap-foot></table-wrap>')
    body3 = "".join(f"<tr><td>s{i}</td><td>{v:.6f}</td></tr>" for i, v in enumerate(col11))
    t3 = ('<table-wrap id="t3"><label>Table 3</label><caption><p>Two header rows</p></caption><table><thead>'
          '<tr><th rowspan="2">id</th><th>score</th></tr><tr><th>mean</th></tr></thead>'
          f'<tbody>{body3}</tbody></table></table-wrap>')
    return t1 + t2 + t3


MOJIBAKE_TITLE = "Womenâ\u0080\u0099s bone health: Î¼g doses"       # the dump's double encoding
REPAIRED_TITLE = "Women\u2019s bone health: \u03bcg doses"


def _article_with_doi(pmcid, body, title="A seeded article", doi=DOI):
    doi_el = f'<article-id pub-id-type="doi">{doi}</article-id>' if doi else ""
    return (f'<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><journal-meta>'
            f'<journal-title-group><journal-title>Journal of Tests</journal-title></journal-title-group>'
            f'</journal-meta><article-meta>'
            f'<article-id pub-id-type="pmcid">{pmcid}</article-id>'
            f'<article-id pub-id-type="pmcid-ver">{pmcid}.1</article-id>{doi_el}'
            f'<title-group><article-title>{title}</article-title></title-group>'
            f'<contrib-group><contrib contrib-type="author"><name><surname>Doe</surname>'
            f'<given-names>Jane</given-names></name></contrib></contrib-group>'
            f'<pub-date><year>2021</year></pub-date></article-meta></front><body>{body}</body>'
            f'<back><sec><title>Data</title><p>See <self-uri xlink:href="art.pdf" content-type="pmc-pdf"/>.</p>'
            f'</sec></back></article>')


def _shard_articles():
    np.random.seed(3)
    col3 = np.random.normal(0, 1, 40)
    a = _article_with_doi("PMC1", _seeded_tables())
    b = _article_with_doi("PMC2", _table(["id", "y"], [[i, f"{v:.6f}"] for i, v in enumerate(col3)]),
                          title=MOJIBAKE_TITLE, doi=None)
    c = ET.tostring(_wide_article(), encoding="unicode")                 # PMC9: wide rows, no seed
    return [a, b, c]


@pytest.fixture(scope="module")
def epmc(tmp_path_factory, small_index_dir):
    base = tmp_path_factory.mktemp("epmc")
    corpus = base / "corpus"
    corpus.mkdir()
    _write_shard(corpus / "PMC1_PMC9.xml.gz", _shard_articles())
    out = base / "run"
    tot = run(out, corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=gpu.available(), nice=0,
              log=lambda *a: None)
    assert tot["articles"] == 3 and tot["errors"] == 0
    verdicts = base / "verdicts.csv"
    with verdicts.open("w", newline="") as f:
        w = csv.DictWriter(f, ["pmcid", "verdict", "category", "auto_category", "note", "reviewer", "time", "title"])
        w.writeheader()
        w.writerow({"pmcid": "PMC1", "verdict": "real_data", "category": "C. measured", "auto_category": "B",
                    "note": "looks measured", "reviewer": "dan", "time": "2026-11-09T10:00:00.000Z", "title": "T"})
        w.writerow({"pmcid": "PMC2", "verdict": "disclosed_sim", "category": "A", "auto_category": "A",
                    "note": "", "reviewer": "dan", "time": "2026-11-09T10:01:00.000Z", "title": "T2"})
        w.writerow({"pmcid": "PMC7", "verdict": "unsure", "category": "", "auto_category": "",
                    "note": "", "reviewer": "dan", "time": "", "title": ""})
        w.writerow({"pmcid": "PMC1", "verdict": "", "category": "", "auto_category": "",
                    "note": "", "reviewer": "", "time": "", "title": ""})
    project = base / "project"
    report = workbench.export_europepmc(out, project, verdicts=verdicts, corpus=corpus, jobs=1,
                                        log=lambda *a: None)
    return {"base": base, "corpus": corpus, "run": out, "project": project, "report": report,
            "verdicts": verdicts}


def _doc(project, slug):
    return json.loads((project / slug / workbench.RUN_DIR_NAME / "findings.v2.json").read_text())


def test_extract_articles_is_faithful(epmc):
    got = extract_articles(epmc["corpus"] / "PMC1_PMC9.xml.gz", ["PMC2", "pmc9"])
    assert set(got) == {"PMC2", "PMC9"}
    root = ET.fromstring(got["PMC2"])
    assert root.tag == "article" and got["PMC2"].startswith(b"<?xml")
    assert b"<td>0" in got["PMC2"] or b"<td>-" in got["PMC2"]           # values as printed
    a = extract_articles(epmc["corpus"] / "PMC1_PMC9.xml.gz", ["PMC1"])["PMC1"]
    assert b'xlink:href="art.pdf"' in a                                    # prefix kept, not ns0


def test_folder_naming_both_ways(epmc):
    from forensic_metascience_ai_toolkit.extraction.jats import find_xml
    project, report = epmc["project"], epmc["report"]
    assert report["n_papers_exported"] == 2 and report["n_articles_with_hits"] == 2
    assert {p["slug"] for p in report["papers"]} == {DOI_SLUG, "pmc2"}
    for slug in (DOI_SLUG, "pmc2"):
        d = project / slug
        assert find_xml(d) == d / f"{slug}.xml"
        prov = json.loads((d / f"{slug}.provenance.json").read_text())
        assert prov["source"] == workbench.EPMC_SOURCE and prov["shard"] == "PMC1_PMC9"
    prov = json.loads((project / DOI_SLUG / f"{DOI_SLUG}.provenance.json").read_text())
    assert prov == {"source": workbench.EPMC_SOURCE, "shard": "PMC1_PMC9", "pmcid": "PMC1",
                    "pmcid_ver": "PMC1.1", "pdf_href": "art.pdf", "year": 2021}


def test_metadata_from_xml_without_network(epmc):
    meta = json.loads((epmc["project"] / DOI_SLUG / "metadata.json").read_text())
    assert meta["source"] == "xml" and meta["doi"] == DOI
    assert meta["title"] == "A seeded article" and meta["year"] == 2021
    assert meta["journal"] == "Journal of Tests" and "Doe" in (meta["authors"] or "")
    meta2 = json.loads((epmc["project"] / "pmc2" / "metadata.json").read_text())
    assert meta2["doi"] is None and meta2["source"] == "xml"
    # the reviewer reads the XML, so it is written repaired, and so is the metadata read from it
    written = (epmc["project"] / "pmc2" / "pmc2.xml").read_bytes()
    assert MOJIBAKE_TITLE.encode("utf-8") not in written and REPAIRED_TITLE.encode("utf-8") in written
    assert meta2["title"] == REPAIRED_TITLE
    doc = _doc(epmc["project"], DOI_SLUG)
    assert doc["paper_title"] == "A seeded article" and doc["paper_metadata"]["doi"]


def test_one_row_per_table_generator_seed(epmc):
    from forensic_metascience_ai_toolkit.discovery import run_kind
    doc = _doc(epmc["project"], DOI_SLUG)
    workbench.validate_document(doc)
    assert run_kind(doc) == "rng_track"
    assert doc["channels"]["rng_track"]["state"] == "ran"
    assert "3 table(s) with cells" in doc["channels"]["rng_track"]["detail"]
    rows = doc["findings"]
    assert sorted(r["slug"] for r in rows) == ["rng_t1_numpy_legacy_7", "rng_t2_numpy_legacy_7",
                                                "rng_t3_numpy_legacy_11"]
    by = {r["inputs"]["table"]: r for r in rows}
    assert by["Table 1"]["inputs"]["axis"] == "column" and by["Table 1"]["inputs"]["column"] == "x"
    assert by["Table 2"]["inputs"]["axis"] == "row" and by["Table 2"]["inputs"]["column"] == "r1"
    assert by["Table 2"]["computed"]["table_grid"]["foot"] == "Simulated inputs."
    for r in rows:
        assert r["producer"] == "rng_track" and r["quarantined"] is True
        assert r["severity"] == r["provisional_severity"] == workbench.TIER_SEVERITY[r["inputs"]["tier"]]
        assert "np.random.seed" in r["title"] and r["title"].startswith(r["inputs"]["table"] + ":")
        assert r["inputs"]["pmcid"] == "PMC1" and r["inputs"]["table_num"] in (1, 2, 3)
        assert r["computed"]["table_grid"]["cells"] and "0" in r["computed"]["table_grid"]["hit_cells"]
        assert "anchor_problem" not in r
    b = _doc(epmc["project"], "pmc2")
    workbench.validate_document(b)
    assert [r["slug"] for r in b["findings"]] == ["rng_t1_numpy_legacy_3"]


def test_every_anchor_parses_to_its_value_in_the_toolkit_grid(epmc):
    from forensic_metascience_ai_toolkit.extraction.jats import extract_xml_text_with_tables
    n_anchors = 0
    for slug in (DOI_SLUG, "pmc2"):
        tables = {t["table_num"]: t for t in
                  extract_xml_text_with_tables(epmc["project"] / slug / f"{slug}.xml", tables="full")["tables"]}
        for r in _doc(epmc["project"], slug)["findings"]:
            assert r["anchors"] and len(r["anchors"]) <= workbench.MAX_CELL_ANCHORS
            for a in r["anchors"]:
                assert a["kind"] == "table_cell" and a["source"] == "article"
                assert a["cells"] == [f"r{a['row']}c{a['col']}"]
                raw = tables[a["table_num"]]["data"][a["row"] - 1][a["col"]]
                assert raw == a["raw"]
                v = parse_cell(raw)[0]
                assert math.isclose(v, a["value"], rel_tol=1e-9, abs_tol=1e-12)
                n_anchors += 1
            assert len(r["anchors"]) == min(workbench.MAX_CELL_ANCHORS, r["computed"]["blocks"][0]["n"])
    assert n_anchors == 40 + 9 + 30 + 40


def test_placed_count_equals_table_reviewers(epmc):
    data = table_review.build(epmc["run"], None, None, epmc["corpus"], jobs=1)
    report = epmc["report"]
    assert data["cells_placed"] == data["cells_total"] > 0
    assert report["n_cells_placed"] == data["cells_placed"]
    assert report["n_cells_unplaced"] == 0 and report["n_rows_table_only"] == 0
    assert report["n_findings"] == 4 and report["channel_states"] == {"ran": 2}


def test_multi_row_header_offset(epmc):
    """Two <thead> rows: the detector's first body row is grid row 3 (1-based); the toolkit folds
    both header rows into one, so that cell is `data-row` 2."""
    row = next(r for r in _doc(epmc["project"], DOI_SLUG)["findings"] if r["inputs"]["table"] == "Table 3")
    grid = row["computed"]["table_grid"]
    assert grid["header_rows"] == 2 and grid["cells"][0][0] == "id" and grid["cells"][1][1] == "mean"
    first = row["computed"]["hit_cells"]["0"][0] if "hit_cells" in row["computed"] else grid["hit_cells"]["0"][0]
    assert first == [2, 1]                                   # detector grid, 0-based, header rows counted
    a = row["anchors"][0]
    assert (a["row"], a["col"]) == (2, 1)                    # toolkit: header is row 1, so body row 0 is row 2
    assert a["row"] == (first[0] + 1) - 2 + 1


def test_verdicts_become_run_scoped_reviews(epmc):
    from forensic_metascience_ai_toolkit.review_io import RNG_DECISIONS, load_review
    v = epmc["report"]["verdicts"]
    assert v["n_rows"] == 4 and v["n_papers_applied"] == 2 and v["n_findings_decided"] == 4
    assert v["unmatched_pmcids"] == ["PMC7"] and v["unknown_verdicts"] == []
    for slug, decision, cat in ((DOI_SLUG, "true_issue", "C. measured"), ("pmc2", "disclosed_simulation", "A")):
        assert decision in RNG_DECISIONS
        rev = load_review(epmc["project"] / slug)
        bucket = rev["runs"][workbench.RUN_DIR_NAME]["issues"]
        doc = _doc(epmc["project"], slug)
        assert set(bucket) == {f["finding_id"] for f in doc["findings"]} | {"__paper__"}
        for key, e in bucket.items():
            assert e["decision"] == decision and e["verdict_scope"] == "paper" and e["rng_category"] == cat
            assert e["reviewer"] == "dan" and e["at"].startswith("2026-11-09")
        assert rev["paper"]["status"] == "complete" and rev["paper"]["reviewed_by"] == "dan"
        assert rev["runs"][workbench.RUN_DIR_NAME]["status"] == "complete"
    assert "__paper__" in json.loads((epmc["project"] / "pmc2" / "review.json").read_text())["issues"]


def test_pmcids_subset_and_hit_free_article(epmc, tmp_path):
    """`--pmcids` restricts the export; an article without hits still gets a folder and a run
    whose channel says what was (not) searched: the reviewer's wide table has monotone rows, which
    the detector does not test, so the channel is `refused`, never an empty result that reads as clean."""
    lst = tmp_path / "ids.txt"
    lst.write_text("pmcid\nPMC9\nPMC2\n")
    project = tmp_path / "project"
    report = workbench.export_europepmc(epmc["run"], project, pmcids=lst, corpus=epmc["corpus"], jobs=1,
                                        log=lambda *a: None)
    assert {p["slug"] for p in report["papers"]} == {"pmc9", "pmc2"} and not (project / DOI_SLUG).exists()
    doc = _doc(project, "pmc9")
    workbench.validate_document(doc)
    assert doc["findings"] == [] and doc["channels"]["rng_track"]["state"] == "refused"
    detail = doc["channels"]["rng_track"]["detail"]
    assert detail.startswith("nothing testable") and "1 table(s) with cells, 0 numeric" in detail
    meta = json.loads((project / "pmc9" / workbench.RUN_DIR_NAME / "run_meta.json").read_text())
    assert meta["source"]["pmcid"] == "PMC9" and meta["inputs"][0]["file"] == "pmc9.xml"
    assert len(meta["inputs"][0]["sha256"]) == 64 and meta["analysed_at"]


def test_dry_run_writes_nothing(epmc, tmp_path):
    project = tmp_path / "nothing_here"
    report = workbench.export_europepmc(epmc["run"], project, corpus=epmc["corpus"], jobs=1, dry_run=True,
                                        log=lambda *a: None)
    assert report["n_papers_exported"] == 2 and report["n_findings"] == 4 and report["dry_run"]
    assert not project.exists()


def test_paper_folder_xml_is_written_repaired(tmp_path):
    from test_europepmc import _article, _table
    garbled = lambda s: s.encode("utf-8").decode("latin-1")
    xml = _article("PMC9", _table(["id", f"TSS ({garbled('°')}Brix)"],
                                  [[i, f"13.{i}{garbled('±')}0.12"] for i in range(10)]))
    paper_dir, facts = workbench.write_paper_folder(tmp_path, "PMC9", xml.encode("utf-8"), shard="s")
    text = facts["xml"].read_text(encoding="utf-8")
    assert "TSS (°Brix)" in text and "13.1±0.12" in text and "Â" not in text
    ET.fromstring(text.encode("utf-8"))


def test_find_paper_dir_follows_papers_moved_into_a_group(tmp_path):
    from rngdetect.report.workbench import find_paper_dir
    proj = tmp_path / "proj"
    (proj / "likely_innocent" / "10.1--moved").mkdir(parents=True)
    (proj / "10.1--top").mkdir()
    assert find_paper_dir(proj, "10.1--top") == proj / "10.1--top"
    assert find_paper_dir(proj, "10.1--moved") == proj / "likely_innocent" / "10.1--moved"
    (proj / "10.1--moved").symlink_to(proj / "likely_innocent" / "10.1--moved")    # temporary link at the old path
    assert find_paper_dir(proj, "10.1--moved") == (proj / "likely_innocent" / "10.1--moved").resolve()
    assert find_paper_dir(proj, "10.1--new") == proj / "10.1--new"
