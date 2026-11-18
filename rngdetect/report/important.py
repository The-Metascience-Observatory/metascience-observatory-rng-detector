"""The "Important" notice in every README of a reproduction repo.

It goes directly after the paper's citation: before the first `## ` heading that follows a
`## Paper` heading (or a `**Paper.**` paragraph), i.e. between "Paper" and "Dataset". A README with
no Paper section (the replay kit's) gets it at the end. `add_important` puts it there, replacing
any earlier copy wherever it was, so it is safe to run again; `has_important` is true only when
the README already has it, unchanged, in that place. `without_important` returns the README
without it, for checks that look at the write-up itself.
"""
from __future__ import annotations

import re

HEADING = "## Important"
TEXT = (
    "Findings discussed in this README file are presented for informational purposes only. Nothing "
    "shown or expressed is intended to be an accusation of misconduct against any party, nor should "
    "be used in place of an independent investigation by responsible authorities. We believe the "
    "material included here is accurate; however, this material has not been independently "
    "verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything "
    "here is based on publicly available information, which may be incomplete or in error. "
    "Additional information, such as raw data or clarification by the authors, could affect the "
    "information presented and any concerns expressed. So far as we know, none of the authors "
    "involved in the production of this material have any financial conflicts of interest with the "
    "research or researchers discussed."
)
SECTION = f"{HEADING}\n\n{TEXT}\n"

# an existing Important section: from its heading to the next level-2 heading or the end
_SECTION_RE = re.compile(r"(?:^|\n)## Important[ \t]*\n.*?(?=\n## |\Z)", re.S)


def without_important(text: str) -> str:
    return _SECTION_RE.sub("", text).rstrip() + "\n"


_PAPER_RE = re.compile(r"## Paper\s*$|\*\*Paper\.\*\*")


def add_important(text: str) -> str:
    lines = without_important(text).split("\n")
    paper = next((i for i, line in enumerate(lines) if _PAPER_RE.match(line)), None)
    nxt = None if paper is None else next((j for j in range(paper + 1, len(lines)) if lines[j].startswith("## ")), None)
    if nxt is None:
        return "\n".join(lines).rstrip() + "\n\n" + SECTION
    return "\n".join(lines[:nxt]).rstrip() + "\n\n" + SECTION + "\n" + "\n".join(lines[nxt:])


def has_important(text: str) -> bool:
    return add_important(text) == text and text.count(HEADING + "\n") == 1
