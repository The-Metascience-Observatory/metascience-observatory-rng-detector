"""Lightweight competing-hypotheses discipline for borderline verdicts and not_counted gaps."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rngdetect.report import competing_hypotheses as CH

HERE = Path(__file__).resolve().parent.parent


def run_gate(paper: Path) -> tuple[int, str]:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    r = subprocess.run(
        [sys.executable, str(HERE / "scripts" / "check_repo.py"), str(paper), "--no-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    return r.returncode, r.stdout


def triage_text(verdict: str, extra: str = "") -> str:
    return (
        "# Triage: Example paper\n\n"
        f"Verdict: {verdict}\n"
        "Decision: pending\n\n"
        "- **What matched:** Table 1, 25 values\n"
        "- **Reason:** Disclosure issue: Methods mention simulation without naming Table 1.\n"
        + extra
        + "- Triaged by TestModel from triage_context.md.\n"
    )


def test_parse_and_validate_alternatives():
    good = (
        "- **Alternative checked:** Table 1 values are imputed missing entries -> open "
        "(Methods p. 4 says 'missing values were replaced', but Table 1 marks no imputed cells)\n"
    )
    assert CH.check_alternative_note(good, context_label="note") == ("ok", [])

    unicode_arrow = (
        "- Alternative checked: Decimal-comma parsing artefact in XML table → ruled out "
        "(verified raw XML cells in 10.1--x.xml match published_values.csv)\n"
    )
    assert CH.check_alternative_note(unicode_arrow, context_label="note") == ("ok", [])

    state, errs = CH.check_alternative_note("Verdict: borderline\n", context_label="note")
    assert state == "missing" and "Alternative checked:" in errs[0]

    for bad in (
        "- **Alternative checked:** maybe simulation\n",
        "- **Alternative checked:** maybe -> ruled out ()\n",
        "- **Alternative checked:** short -> open (too)\n",
    ):
        state, errs = CH.check_alternative_note(bad, context_label="note")
        assert state == "invalid" and errs, bad


def test_check_repo_handles_borderline_alternatives(tmp_path: Path):
    # Non-borderline note does not trigger the check.
    finding = tmp_path / "finding"
    finding.mkdir()
    (finding / "rng_triage.md").write_text(triage_text("finding"))
    rc, out = run_gate(finding)
    assert rc == 0 and "RESULT: PASS" in out and "Alternative checked" not in out

    # Borderline note without Alternative checked warns (backward compatible).
    missing = tmp_path / "borderline_old"
    missing.mkdir()
    (missing / "rng_triage.md").write_text(triage_text("borderline"))
    rc, out = run_gate(missing)
    assert rc == 0 and "warn  borderline triage note has no 'Alternative checked:' line" in out

    # Borderline note with valid Alternative checked passes cleanly.
    ok_dir = tmp_path / "borderline_ok"
    ok_dir.mkdir()
    ok_line = (
        "- **Alternative checked:** Methods simulation covers Table 1 -> open "
        "(Methods section 2.3 states 'synthetic baselines were generated' without naming Table 1)\n"
    )
    (ok_dir / "rng_triage.md").write_text(triage_text("borderline", ok_line))
    rc, out = run_gate(ok_dir)
    assert rc == 0 and "ok   borderline triage note records a tested alternative explanation" in out

    # Borderline note with malformed Alternative checked fails (BAD).
    bad_dir = tmp_path / "borderline_bad"
    bad_dir.mkdir()
    (bad_dir / "rng_triage.md").write_text(triage_text("borderline", "- **Alternative checked:** unclear\n"))
    rc, out = run_gate(bad_dir)
    assert rc == 1 and "BAD  Alternative checked (#1):" in out


def test_check_repo_checks_recipe_md_when_claims_has_not_counted(tmp_path: Path):
    paper = tmp_path / "10.1--nc"
    paper.mkdir()
    (paper / "rng_triage.md").write_text(triage_text("finding"))
    repo = paper / "J-2024-PMC1-10.1--nc-table"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    assert subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], env=env).returncode == 0
    (repo / "README.md").write_text('# Reproducing data in "X" with a random number generator\n')
    (repo / "claims.csv").write_text(
        "group,tier,columns,rows,free_parameters,position,tolerance,extension_column,seed,selected_from,note\n"
        "g1,detector,x,1-20,2,detector,,,42,,core\n"
        "g2,not_counted,x,21-25,0,,,,42,,clipped\n"
    )
    (repo / "recipe.md").write_text("Plain recipe: Draws 0-19.\nNot reproduced: rows 21-25.\n")
    assert subprocess.run(["git", "-C", str(repo), "add", "-A"], env=env).returncode == 0
    assert subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=x", "-c", "user.email=x@users.noreply.github.com",
         "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"],
        env=env,
    ).returncode == 0

    _, out_warn = run_gate(paper)
    assert "warn  recipe.md (with not_counted rows in claims.csv) has no 'Alternative checked:' line" in out_warn, out_warn

    (repo / "recipe.md").write_text(
        "Plain recipe: Draws 0-19.\n"
        "Not reproduced: rows 21-25.\n"
        "Alternative checked: Rows 21-25 are clipped at zero -> supported "
        "(compare.csv shows all 5 draws below 0 printed as 0.0)\n"
    )
    _, out_ok = run_gate(paper)
    assert "ok   recipe.md records a tested alternative explanation for not_counted rows" in out_ok, out_ok


def test_prompts_document_alternative_checked():
    for rel in ("prompts/triage_agent.md", "prompts/repo_recipe_agent.md"):
        assert "Alternative checked:" in (HERE / rel).read_text(encoding="utf-8"), rel
