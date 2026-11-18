"""The "Important" notice every README in a reproduction repo ends with.

`add_important` puts the section at the end of a README, replacing any earlier copy, so it is
safe to run again. `has_important` is true only when the README ends with the exact section.
`without_important` returns the README without it, for checks that look at the write-up itself.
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


def add_important(text: str) -> str:
    return without_important(text).rstrip() + "\n\n" + SECTION


def has_important(text: str) -> bool:
    return text.rstrip().endswith("\n" + SECTION.rstrip()) and text.count(HEADING + "\n") == 1
