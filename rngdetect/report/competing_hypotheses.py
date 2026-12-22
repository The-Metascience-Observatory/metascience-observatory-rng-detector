"""Lightweight competing-hypotheses check for borderline verdicts and partial-match gaps.

Adapted from alectionary/vibe-math (5729b7752f07e78cacdc6cc245873e21d314690a), Apache-2.0
(.agents/skills/replication-paper/scripts/disagreements.py).

Expected line format in `rng_triage.md` (for `borderline` verdicts) or `recipe.md` (when
`claims.csv` has `not_counted` rows):

    - **Alternative checked:** <innocent or parsing hypothesis> -> <ruled out | supported | open> (<quote, section, file, or check>)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

OUTCOMES = ("ruled out", "supported", "open")

ALTERNATIVE_LINE_RE = re.compile(
    r"^[-*\s]*\**Alternative\s+checked:?\**:?\s*(.*)$",
    re.M | re.I,
)

ENTRY_RE = re.compile(
    r"^(?P<hypothesis>.+?)\s*(?:->|→)\s*"
    r"(?P<outcome>ruled\s+out|supported|open)\b\s*"
    r"\((?P<evidence>.+)\)\s*$",
    re.I,
)


def parse_alternatives(text: str) -> list[dict[str, str | None]]:
    """Extract every `Alternative checked:` line with parsed hypothesis, outcome, and evidence."""
    found: list[dict[str, str | None]] = []
    for match in ALTERNATIVE_LINE_RE.finditer(text):
        raw = match.group(1).strip()
        parsed = ENTRY_RE.match(raw)
        if parsed:
            outcome = re.sub(r"\s+", " ", parsed.group("outcome").strip().lower())
            found.append({
                "raw": raw,
                "hypothesis": parsed.group("hypothesis").strip(),
                "outcome": outcome,
                "evidence": parsed.group("evidence").strip(),
            })
        else:
            found.append({"raw": raw, "hypothesis": None, "outcome": None, "evidence": None})
    return found


def check_alternative_note(text: str, *, context_label: str) -> tuple[str, list[str]]:
    """Check whether `text` records at least one well-formed tested alternative explanation.

    Returns `(state, errors)` where `state` is:
      - `ok`: at least one `Alternative checked:` line states hypothesis, outcome, and evidence;
      - `missing`: no `Alternative checked:` line is present;
      - `invalid`: one or more `Alternative checked:` lines are incomplete or malformed.
    """
    entries = parse_alternatives(text)
    if not entries:
        return "missing", [
            f"{context_label} has no 'Alternative checked:' line "
            "('<hypothesis> -> <ruled out | supported | open> (<quote, file, or check>)')"
        ]

    errors: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        hyp = entry["hypothesis"]
        outcome = entry["outcome"]
        evidence = entry["evidence"]
        if hyp is None or outcome is None or evidence is None:
            errors.append(
                f"Alternative checked (#{idx}): use '<hypothesis> -> <ruled out | supported | open> (<evidence>)'"
            )
            continue
        if len(hyp) < 8:
            errors.append(f"Alternative checked (#{idx}): hypothesis is too short to be specific")
        if outcome not in OUTCOMES:
            errors.append(f"Alternative checked (#{idx}): outcome must be one of {', '.join(OUTCOMES)}")
        if len(evidence) < 8:
            errors.append(f"Alternative checked (#{idx}): cite a specific quote, section, file, or check in (...)")
    return ("invalid", errors) if errors else ("ok", [])


def has_not_counted_rows(claims_csv: Path) -> bool:
    """True when `claims.csv` lists any row with `tier == 'not_counted'`."""
    if not claims_csv.is_file():
        return False
    try:
        with claims_csv.open(encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("tier") or "").strip().lower() == "not_counted":
                    return True
    except OSError:
        return False
    return False
