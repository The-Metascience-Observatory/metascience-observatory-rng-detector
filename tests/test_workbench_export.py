"""Export to the forensic-metascience workbench (findings-v2, producer `rng_track`).

Skipped unless the toolkit (>= 1.101.0) is importable, e.g.
PYTHONPATH=<toolkit>/src:<this checkout>.
"""

import json
import shutil

import numpy as np
import pytest

tk = pytest.importorskip("forensic_metascience_ai_toolkit.core.prompts")
if "rng_track" not in tk.PRODUCERS:
    pytest.skip("toolkit predates rng_track", allow_module_level=True)

import rngdetect.screen as screen
from rngdetect.report import workbench


@pytest.fixture(scope="module")
def project(tmp_path_factory, small_index_dir):
    """A two-paper project: one seeded strip plot, one figure-free PDF."""
    import fitz
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    root = tmp_path_factory.mktemp("proj") / "demo_project"
    hit = root / "10.1234--seeded"
    hit.mkdir(parents=True)
    np.random.seed(42)
    fig, ax = plt.subplots()
    for i, c in enumerate((0.6, 0.7, 0.8)):
        ax.scatter(np.random.normal(c, 0.05, 40), np.full(40, i) + np.random.uniform(-0.25, 0.25, 40), s=8)
    ax.set_xlabel("AUC")
    fig.savefig(hit / "10.1234--seeded.pdf")
    plt.close(fig)
    (hit / "metadata.json").write_text(json.dumps({"title": "A seeded demo", "doi": "10.1234/seeded"}))
    clean = root / "10.1234--blank"
    clean.mkdir()
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "No figures in this paper.")
    doc.save(clean / "10.1234--blank.pdf")
    run = tmp_path_factory.mktemp("run")
    screen._INDEX = None
    for pdf in (hit / "10.1234--seeded.pdf", clean / "10.1234--blank.pdf"):
        res = screen.screen_file(pdf, small_index_dir)
        (run / (pdf.name + ".json")).write_text(json.dumps(res))
    report = workbench.export(run, root)
    return root, report


def _doc(root, name):
    return json.loads((root / name / workbench.RUN_DIR_NAME / "findings.v2.json").read_text())


def test_report_counts(project):
    _, report = project
    assert report["n_papers_exported"] == 2
    assert report["channel_states"] == {"ran": 1, "refused": 1}
    assert report["papers_with_findings"] == ["10.1234--seeded"]


def test_seeded_paper_row(project):
    root, _ = project
    doc = _doc(root, "10.1234--seeded")
    workbench.validate_document(doc)
    assert doc["channels"]["rng_track"]["state"] == "ran"
    assert doc["adjudication"] == {"ran": False}
    assert doc["provenance"]["analysed_at_source"] == "recorded"
    rows = doc["findings"]
    assert len(rows) == 1                                  # one row per (file, page, generator, seed)
    row = rows[0]
    assert row["producer"] == "rng_track" and row["technique"] == "no_tool_exists"
    assert row["quarantined"] is True and row["quarantine_reason"]
    assert row["provisional_severity"] == row["severity"] == 3     # tier 1, QUARANTINE_CAP
    assert row["inputs"]["seed"] == 42 and row["inputs"]["generator"].startswith("numpy_legacy")
    assert "np.random.seed(42)" in row["title"]
    assert row["finding_id"].startswith("f_")
    anchor = row["anchors"][0]
    assert anchor["kind"] == "page_bbox" and anchor["page"] == 1 and len(anchor["bbox"]) == 4
    assert "np.random.seed(42)" in row["computed"]["replay"]
    for banned in ("fabricat", "fraud", "manipulat"):
        assert banned not in (row["title"] + row["description"]).lower()


def test_figure_free_paper_is_refused_not_clean(project):
    root, _ = project
    doc = _doc(root, "10.1234--blank")
    workbench.validate_document(doc)
    assert doc["findings"] == []
    assert doc["channels"]["rng_track"]["state"] == "refused"
    assert "nothing testable" in doc["channels"]["rng_track"]["detail"]


def test_run_meta_records_inputs_and_provenance(project):
    root, _ = project
    meta = json.loads((root / "10.1234--seeded" / workbench.RUN_DIR_NAME / "run_meta.json").read_text())
    assert meta["kind"] == "rng_track" and meta["analysed_at"]
    assert meta["inputs"][0]["file"] == "10.1234--seeded.pdf" and len(meta["inputs"][0]["sha256"]) == 64
    assert meta["code_sha256"] and meta["index"]["n_streams"] > 0


def test_toolkit_classifies_the_run_as_a_component(project):
    from forensic_metascience_ai_toolkit.discovery import run_kind
    root, _ = project
    assert run_kind(_doc(root, "10.1234--seeded")) == "rng_track"


def test_files_outside_paper_folders_are_reported(project, tmp_path):
    root, _ = project
    stray = tmp_path / "stray.pdf"
    shutil.copy(root / "10.1234--blank" / "10.1234--blank.pdf", stray)
    by_paper, unmapped, unscreened = workbench.map_results([{"file": str(stray)}], root)
    assert unmapped == [str(stray)] and not by_paper and len(unscreened) == 2


def test_only_with_findings_skips_clean_papers(project, tmp_path, small_index_dir):
    """--only-with-findings: the clean paper gets no run folder and is only counted."""
    root, _ = project
    copy = tmp_path / "demo_project"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns(workbench.RUN_DIR_NAME))
    run = tmp_path / "run"
    run.mkdir()
    screen._INDEX = None
    for pdf in sorted(copy.glob("*/*.pdf")):
        (run / (pdf.name + ".json")).write_text(json.dumps(screen.screen_file(pdf, small_index_dir)))
    report = workbench.export(run, copy, only_with_findings=True)
    assert report["n_papers_exported"] == 1 and report["n_papers_without_findings_not_written"] == 1
    assert (copy / "10.1234--seeded" / workbench.RUN_DIR_NAME / "findings.v2.json").exists()
    assert not (copy / "10.1234--blank" / workbench.RUN_DIR_NAME).exists()
