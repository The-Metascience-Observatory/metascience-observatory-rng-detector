"""Check that each downloaded PDF is the article its DOI names, not a supplement or a stray file.

    python scripts/check_fetched.py LIST.csv PROJECT_DIR

A PDF passes when its first two pages carry the DOI, or at least 60% of the title's
content words. Supplementary-information, peer-review and reporting-summary files fail
even when the title matches. Writes PROJECT_DIR/_screen_list.txt (PDFs that pass) and
PROJECT_DIR/_fetch_check.csv (every DOI with its status), and prints the tally.
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import fitz

STOP = set("a an the of and or in on for to with by from at as is are be via using its into".split())
NOT_ARTICLE = re.compile(r"supplementary (information|materials?|data|figures?)\b|peer review file|"
                         r"reporting summary|reviewers'? comments", re.I)


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2 and w not in STOP]


def check(pdf: Path, doi: str, title: str) -> str:
    try:
        doc = fitz.open(pdf)
    except Exception:
        return "unreadable"
    if doc.page_count == 0:
        return "unreadable"
    head = " ".join(doc[i].get_text() for i in range(min(2, doc.page_count)))
    low = re.sub(r"\s+", " ", head.lower())
    top = low[:600]
    if NOT_ARTICLE.search(top) and doc.page_count < 40:
        return "supplement_or_review_file"
    if doi.lower() in low or doi.split("/", 1)[-1].lower() in low:
        return "ok"
    tw = words(title)
    if tw:
        have = set(words(low))
        if sum(w in have for w in tw) / len(tw) >= 0.6:
            return "ok"
    return "title_mismatch"


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    proj = Path(sys.argv[2])
    tally, keep, out = Counter(), [], []
    for r in rows:
        doi = r["DOI"].strip().lower()
        pdf = proj / doi.replace("/", "--") / f"{doi.replace('/', '--')}.pdf"
        st = check(pdf, doi, r.get("title", "")) if pdf.exists() else "missing"
        tally[st] += 1
        out.append({"DOI": doi, "status": st, "pdf": str(pdf) if pdf.exists() else ""})
        if st == "ok":
            keep.append(str(pdf))
    (proj / "_screen_list.txt").write_text("\n".join(keep) + "\n")
    with (proj / "_fetch_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["DOI", "status", "pdf"])
        w.writeheader()
        w.writerows(out)
    print(proj.name, dict(tally))


if __name__ == "__main__":
    main()
