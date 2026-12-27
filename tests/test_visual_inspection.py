"""Visual-inspection enforcement for figure-finding triage notes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from rngdetect.report import triage_note as T

HERE = Path(__file__).resolve().parent.parent


def make_paper(tmp_path: Path, note_text: str, images: tuple[str, ...] = ()) -> Path:
    paper = tmp_path / "10.1--fig"
    review = paper / "forensic_review_rng"
    review.mkdir(parents=True)
    for name in images:
        (review / name).write_bytes(b"\x89PNG\r\n\x1a\n")
    (paper / "rng_triage.md").write_text(note_text, encoding="utf-8")
    return paper


def run_gate(paper: Path) -> tuple[int, str]:
    r = subprocess.run(
        [sys.executable, str(HERE / "scripts" / "check_repo.py"), str(paper), "--no-run"],
        capture_output=True,
        text=True,
    )
    return r.returncode, r.stdout


def base_note(extra: str = "") -> str:
    return (
        "# Triage: Example paper\n\n"
        "Verdict: finding\n"
        "Decision: pending\n\n"
        "- **What matched:** Figure 2 y-axis, 40 values\n"
        + extra
        + "- Triaged by TestModel from triage_context.md.\n"
    )


def test_non_figure_folder_is_not_applicable(tmp_path: Path):
    paper = make_paper(tmp_path, base_note())
    assert T.visual_inspection_errors(paper, (paper / "rng_triage.md").read_text()) == ("not_applicable", [])
    rc, out = run_gate(paper)
    assert rc == 0 and "RESULT: PASS" in out and "Figures inspected" not in out


def test_complete_figures_inspected_passes(tmp_path: Path):
    imgs = ("triage_fig_1.png", "triage_page_1.png", "triage_fig_2.png", "triage_page_2.png")
    line = "- **Figures inspected:** `triage_fig_1.png`, `triage_page_1.png`, `triage_fig_2.png`, `triage_page_2.png`\n"
    paper = make_paper(tmp_path, base_note(line), images=imgs)
    assert T.parse_figures_inspected((paper / "rng_triage.md").read_text()) == sorted(imgs)
    assert T.visual_inspection_errors(paper, (paper / "rng_triage.md").read_text()) == ("ok", [])
    rc, out = run_gate(paper)
    assert rc == 0 and "ok   figure triage note records visual inspection" in out


def test_missing_figures_inspected_warns_for_backward_compatibility(tmp_path: Path):
    imgs = ("triage_fig_1.png", "triage_page_1.png")
    paper = make_paper(tmp_path, base_note(), images=imgs)
    state, errs = T.visual_inspection_errors(paper, (paper / "rng_triage.md").read_text())
    assert state == "missing" and "triage_fig_1.png" in errs[0] and "triage_page_1.png" in errs[0]
    rc, out = run_gate(paper)
    assert rc == 0 and "warn " in out and "Figures inspected:" in out and "RESULT: PASS" in out


def test_partial_or_text_only_or_nonexistent_figures_inspected_fails(tmp_path: Path):
    imgs = ("triage_fig_1.png", "triage_page_1.png")

    partial = make_paper(tmp_path / "a", base_note("- **Figures inspected:** triage_fig_1.png\n"), images=imgs)
    rc, out = run_gate(partial)
    assert rc == 1 and "BAD  Figures inspected: missing triage_page_1.png" in out

    text_only = make_paper(tmp_path / "b", base_note("- **Figures inspected:** triage_context.md\n"), images=imgs)
    rc, out = run_gate(text_only)
    assert rc == 1 and "BAD  Figures inspected: names no rendered" in out

    bogus = make_paper(
        tmp_path / "c",
        base_note("- **Figures inspected:** triage_fig_1.png, triage_page_1.png, triage_fig_9.png\n"),
        images=imgs,
    )
    rc, out = run_gate(bogus)
    assert rc == 1 and "BAD  Figures inspected: names nonexistent file(s) triage_fig_9.png" in out


def test_triage_prompt_documents_figures_inspected():
    text = (HERE / "prompts" / "triage_agent.md").read_text(encoding="utf-8")
    assert "**Figures inspected:**" in text
