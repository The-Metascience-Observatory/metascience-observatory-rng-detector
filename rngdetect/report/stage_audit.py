"""Stage E audit validation and README revision/process-leakage cue checks.

Adapted from alectionary/vibe-math (5729b7752f07e78cacdc6cc245873e21d314690a), Apache-2.0
(.agents/skills/replication-paper/scripts/stage_checks.py and references/editorial-review.md).
"""

from __future__ import annotations

import re

#: Six Stage E checks that require brief grounded observations even on `agree`.
STAGE_E_CHECKS = (
    "replay",
    "plain_recipe",
    "transcription",
    "overfitting",
    "independence",
    "free_parameters",
)

#: Narrow review cues for draft/revision process leakage into standalone READMEs.
#: Cues are review flags (`warn`), never a word ban or a standalone-prose proof.
PROCESS_CUES = re.compile(
    r"\bprevious\s+(?:draft|version\s+of\s+(?:this|the)\s+(?:repo|repository|README|paper|manuscript))\b"
    r"|\bearlier\s+(?:draft|version|repo|repository|manuscript)\b"
    r"|\bremain(?:s)?\s+unchanged\b"
    r"|\blatest\s+continuation\b"
    r"|\bpermission\s+retr(?:y|ies)\b"
    r"|\b(?:now|still)\s+(?:awaiting|pending)\s+(?:approval|merge|release|review)\b",
    re.I,
)


def _strip_ignored_blocks(text: str) -> str:
    """Blank out fenced code blocks and backfilled kit sections while preserving line numbers."""
    def _blank(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    cleaned = re.sub(r"<!-- rngdetect-kit:start -->.*?<!-- rngdetect-kit:end -->", _blank, text, flags=re.S)
    cleaned = re.sub(r"```.*?```", _blank, cleaned, flags=re.S)
    return cleaned


def find_process_cues(text: str) -> list[tuple[int, str]]:
    """Return `(1-based line number, matched phrase)` for revision/process-leakage cues in README prose."""
    cleaned = _strip_ignored_blocks(text)
    hits: list[tuple[int, str]] = []
    for line_no, line in enumerate(cleaned.splitlines(), start=1):
        for match in PROCESS_CUES.finditer(line):
            hits.append((line_no, match.group(0)))
    return hits


def _nonempty_str(value: object, *, min_len: int = 1) -> bool:
    return isinstance(value, str) and len(value.strip()) >= min_len


def validate_check_json(chk: object, *, require_evidence: bool = True) -> list[str]:
    """Validate a Stage E `check.json` record for logical consistency and grounded audit evidence.

    Returns a list of error strings (empty when valid).
    """
    if not isinstance(chk, dict):
        return ["check.json must be a JSON object"]

    errors: list[str] = []
    verdict = chk.get("verdict")
    if verdict not in ("agree", "disagree"):
        errors.append("verdict must be 'agree' or 'disagree'")

    for key in ("overfitted_groups", "dependent_groups"):
        if not isinstance(chk.get(key), list):
            errors.append(f"{key} must be a list")

    for key in ("recipe_words_sufficient", "free_parameters_agree"):
        if not isinstance(chk.get(key), bool):
            errors.append(f"{key} must be a boolean")

    for key in ("replay_exit", "own_script_matched", "counted_in_readme", "transcription_ok"):
        val = chk.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            errors.append(f"{key} must be an integer")

    if verdict == "agree":
        if chk.get("replay_exit") != 0:
            errors.append("verdict 'agree' conflicts with non-zero replay_exit")
        if chk.get("recipe_words_sufficient") is not True:
            errors.append("verdict 'agree' conflicts with recipe_words_sufficient != true")
        if chk.get("free_parameters_agree") is not True:
            errors.append("verdict 'agree' conflicts with free_parameters_agree != true")
        if chk.get("overfitted_groups"):
            errors.append("verdict 'agree' conflicts with non-empty overfitted_groups")
        if chk.get("dependent_groups"):
            errors.append("verdict 'agree' conflicts with non-empty dependent_groups")
        counted = chk.get("counted_in_readme")
        matched = chk.get("own_script_matched")
        if isinstance(counted, int) and not isinstance(counted, bool):
            if counted <= 0:
                errors.append("verdict 'agree' requires counted_in_readme > 0")
            elif isinstance(matched, int) and not isinstance(matched, bool) and matched < counted:
                errors.append(f"verdict 'agree' conflicts with own_script_matched ({matched}) < counted_in_readme ({counted})")
        tok = chk.get("transcription_ok")
        if isinstance(tok, int) and not isinstance(tok, bool) and tok <= 0:
            errors.append("verdict 'agree' requires transcription_ok > 0")

    if require_evidence and verdict == "agree":
        checks = chk.get("checks")
        if not isinstance(checks, dict):
            errors.append("missing grounded 'checks' object (required even on agree)")
        else:
            for name in STAGE_E_CHECKS:
                if not _nonempty_str(checks.get(name), min_len=10):
                    errors.append(f"checks.{name} must record a brief grounded observation")

        spots = chk.get("transcription_spot_checks")
        if not isinstance(spots, list) or not spots:
            errors.append("missing grounded 'transcription_spot_checks' list")
        else:
            ok_count = 0
            for i, item in enumerate(spots):
                if not isinstance(item, dict):
                    errors.append(f"transcription_spot_checks[{i}] must be an object")
                    continue
                if not _nonempty_str(item.get("location")) or "source" not in item or "csv" not in item:
                    errors.append(f"transcription_spot_checks[{i}] needs location, source, and csv")
                if item.get("ok") is True:
                    ok_count += 1
            tok = chk.get("transcription_ok")
            if isinstance(tok, int) and not isinstance(tok, bool) and ok_count != tok:
                errors.append(f"transcription_spot_checks ok count ({ok_count}) != transcription_ok ({tok})")

        params = chk.get("free_parameters_detail")
        if not isinstance(params, list) or not params:
            errors.append("missing grounded 'free_parameters_detail' list")
        else:
            for i, item in enumerate(params):
                if not isinstance(item, dict) or not _nonempty_str(item.get("group")):
                    errors.append(f"free_parameters_detail[{i}] needs a group name")
                    continue
                claimed = item.get("claimed")
                recounted = item.get("recounted")
                if (isinstance(claimed, bool) or not isinstance(claimed, int)
                        or isinstance(recounted, bool) or not isinstance(recounted, int)):
                    errors.append(f"free_parameters_detail[{i}] needs integer claimed and recounted counts")
                elif claimed != recounted:
                    errors.append(
                        f"free_parameters_detail[{i}] ({item['group']}): claimed {claimed} != recounted {recounted}"
                    )
                if not isinstance(item.get("parameters"), list):
                    errors.append(f"free_parameters_detail[{i}] needs a parameters list")

    return errors
