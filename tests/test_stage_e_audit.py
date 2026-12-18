"""Stage E structured audit evidence validation and README process-leakage cues."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rngdetect.report import stage_audit as S

HERE = Path(__file__).resolve().parent.parent


def valid_check_json() -> dict:
    return {
        "replay_last_line": "30 of 30 values reproduced",
        "replay_exit": 0,
        "own_script_matched": 30,
        "counted_in_readme": 30,
        "recipe_words_sufficient": True,
        "transcription_ok": 2,
        "overfitted_groups": [],
        "dependent_groups": [],
        "free_parameters_agree": True,
        "checks": {
            "replay": "Ran replay.py in scratch; exited 0 with 30 of 30 reproduced.",
            "plain_recipe": "Wrote plain NumPy script from 'Recipe in plain words' alone; matched all 30 cells.",
            "transcription": "Spot-checked rows 1 and 30 against Table 2 in article XML; all exact.",
            "overfitting": "No per-row constants, lookup tables, or index branches in replay.py.",
            "independence": "Single detector group; no derived copies counted.",
            "free_parameters": "Recounted 2 constants (a=750, b=1500), matching claims.csv.",
        },
        "transcription_spot_checks": [
            {"location": "Table 2 row 1 col Weight", "source": "1311.8", "csv": "1311.8", "ok": True},
            {"location": "Table 2 row 30 col Weight", "source": "912.4", "csv": "912.4", "ok": True},
        ],
        "free_parameters_detail": [
            {"group": "table2_weight", "claimed": 2, "recounted": 2, "parameters": ["750", "1500"]},
        ],
        "verdict": "agree",
        "notes": "All checks passed.",
    }


def test_valid_stage_e_check_json_passes():
    assert S.validate_check_json(valid_check_json()) == []


def test_bare_boolean_agree_without_grounded_evidence_fails():
    bare = {
        "replay_last_line": "30 of 30",
        "replay_exit": 0,
        "own_script_matched": 30,
        "counted_in_readme": 30,
        "recipe_words_sufficient": True,
        "transcription_ok": 10,
        "overfitted_groups": [],
        "dependent_groups": [],
        "free_parameters_agree": True,
        "verdict": "agree",
        "notes": "",
    }
    errs = S.validate_check_json(bare)
    assert any("checks" in e for e in errs)
    assert any("transcription_spot_checks" in e for e in errs)
    assert any("free_parameters_detail" in e for e in errs)
    assert S.validate_check_json(bare, require_evidence=False) == []


def test_contradictory_agree_fails():
    chk = valid_check_json()
    chk["overfitted_groups"] = ["g1"]
    chk["free_parameters_detail"][0]["recounted"] = 3
    chk["own_script_matched"] = 25
    errs = S.validate_check_json(chk)
    assert any("overfitted_groups" in e for e in errs)
    assert any("claimed 2 != recounted 3" in e for e in errs)
    assert any("own_script_matched (25) < counted_in_readme (30)" in e for e in errs)


def test_disagree_does_not_require_agree_counts():
    chk = valid_check_json()
    chk["verdict"] = "disagree"
    chk["own_script_matched"] = 0
    chk["recipe_words_sufficient"] = False
    chk.pop("checks")
    chk.pop("transcription_spot_checks")
    chk.pop("free_parameters_detail")
    assert S.validate_check_json(chk) == []


def test_process_cues_flag_leakage_and_skip_code_and_normal_prose():
    prose = (
        "# Repo\n\n"
        "Unlike the previous draft, the table below remains unchanged.\n"
        "This section is still pending approval.\n"
        "```python\n"
        "# earlier draft note inside code block should be ignored\n"
        "```\n"
        "The previous study reported n = 30.\n"
    )
    hits = S.find_process_cues(prose)
    phrases = [m.lower() for _, m in hits]
    assert "previous draft" in phrases
    assert "remains unchanged" in phrases
    assert "still pending approval" in phrases
    assert not any("earlier draft" in p for p in phrases), "fenced code blocks must be skipped"
    assert not any("previous study" in p for p in phrases), "normal prose must not be flagged"


def test_check_repo_warns_on_process_cues_without_failing(tmp_path: Path):
    paper = tmp_path / "10.1--cue"
    paper.mkdir()
    (paper / "rng_triage.md").write_text("# Triage: x\n\nVerdict: finding\nDecision: repo\n")
    repo = paper / "J-2024-PMC1-10.1--cue-plots"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    assert subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], env=env).returncode == 0
    (repo / "README.md").write_text(
        '# Reproducing data in "X" with a random number generator\n\n'
        "- Summary bullet.\n\n"
        "Compared with the previous draft, this section remains unchanged.\n"
    )
    assert subprocess.run(["git", "-C", str(repo), "add", "README.md"], env=env).returncode == 0
    assert subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=x", "-c", "user.email=x@users.noreply.github.com",
         "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"],
        env=env,
    ).returncode == 0

    out = subprocess.run(
        [sys.executable, str(HERE / "scripts" / "check_repo.py"), str(paper), "--no-run"],
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    assert "warn  no revision/process-leakage cues in README" in out, out
    assert "previous draft" in out and "remains unchanged" in out


def test_repo_check_prompt_documents_grounded_fields():
    text = (HERE / "prompts" / "repo_check_agent.md").read_text(encoding="utf-8")
    for key in ("transcription_spot_checks", "free_parameters_detail", '"checks"'):
        assert key in text, key
    for name in S.STAGE_E_CHECKS:
        assert f'"{name}"' in text, name
