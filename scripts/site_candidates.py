"""Candidates for the public findings site, from the rng_europepmc_screen paper folders.

    python scripts/site_candidates.py PROJECT_DIR OUT_DIR

Writes OUT_DIR/europepmc-rng.tables.json and OUT_DIR/europepmc-rng.supplements.json, one entry per
paper that has findings of that kind (its `source`), and prints why papers are not eligible. Load
each with `python -m findings_publisher import europepmc-rng <file>` (the website repo's
`publisher/`); that command and the site's gate decide what is shown. This script reads the folders and writes only the two files.

A paper is eligible (`ai_eligible`) when all of these hold:
- it is not in a group folder such as `likely_innocent/`;
- `rng_triage.md` gives Category B or C and a decision other than "not reproducible";
- the note does not call the match a screen artefact;
- at least one finding of this kind has a replay kit that reproduced every claimed value
  (only those findings are listed);
- the public text passes the neutral-language check.
"""
import datetime as dt
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rngdetect.report.workbench import _GEN_PHRASE  # noqa: E402
from rngdetect.sources.jats_tables import fix_text  # noqa: E402

# One site card since 2026-12-11 (`europepmc-rng`): each list is one `source` of it, and the
# import replaces only that source's papers. A paper with both kinds is in both lists; the card
# has one row per paper, so the list imported last wins for it.
SLUGS = {"table": "europepmc-rng.tables", "sheet": "europepmc-rng.supplements"}
PROJECT = "europepmc-rng"
BANNED = re.compile(r"fabricat|fraud|\bfake|misconduct|falsif", re.I)
PRIVATE = re.compile(r"/home/|/media/|not pushed|local only|\bRepo\b\W", re.I)


def kind_of(finding: dict) -> str:
    i = finding.get("inputs") or {}
    return "table" if ("table_id" in i or "table" in i) else "sheet"


def triage(text: str) -> dict:
    cat = re.search(r"^\**Category\**:?\**\s*([ABC])\b", text, re.M | re.I)
    dec = re.search(r"^\**Decision\**:?\**\s*(repo|note only|not reproducible|pending)", text, re.M | re.I)
    art = re.search(r"screen artefact\W+(yes|possibly|no)\b", text, re.I)
    who = re.search(r"(?:Triaged|Prepared) by ([A-Z][\w -]*?\d(?:\.\d+)?)", text)
    return {"category": cat.group(1).upper() if cat else None,
            "decision": dec.group(1).lower() if dec else None,
            "artefact": art.group(1).lower() if art else "no",
            "model": who.group(1) if who else None}


def public_note(text: str) -> str:
    """The triage note without its header lines and without anything about local paths or repos."""
    body = re.sub(r"^(#.*|\**Category\**:.*|\**Decision\**:.*)$", "", text, flags=re.M)
    blocks = re.split(r"\n\s*\n|\n(?=- )", body)
    return "\n\n".join(b.strip() for b in blocks if b.strip() and not PRIVATE.search(b))


def readme_summary(repo: Path) -> str | None:
    readme = repo / "README.md"
    if not readme.exists():
        return None
    # both layouts the repo agents write: a bold lead (258 repos) and a "## Summary" heading (46)
    m = re.search(r"^(?:\*\*Summary\*\*:?|## Summary)[ \t]*\n(.*?)(?=\n#{1,6} |\n<!--|\Z)",
                  readme.read_text(errors="replace"), re.S | re.M)
    return m.group(1).strip() if m else None


def public_repos(org: str = "Metascience-Observatory-Reproductions") -> set[str]:
    try:
        out = subprocess.run(["gh", "repo", "list", org, "--limit", "2000", "--visibility", "public",
                              "--json", "name", "-q", ".[].name"], capture_output=True, text=True,
                             timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return set()          # unknown = no links
    return set(out.split())


def full_title(f: dict) -> str:
    """The finding's title; rebuilt from its inputs when the stored one was cut short."""
    title = fix_text(f["title"])
    if not title.endswith("…"):
        return title
    i = f["inputs"]
    lang, call = _GEN_PHRASE.get(i["generator"].split(":")[0], (i["generator"].split(":")[0], "seed {s}"))
    where = fix_text(f.get("location") or title.split(":")[0])
    if len(where) > 140:
        where = where[:140].rsplit(" ", 1)[0] + " …"
    return f"{where}: {i['n_values']} values reproduce {lang} {call.format(s=i['seed'])} draws"


def one_line(findings: list[dict]) -> str:
    first = findings[0]["title"].rstrip(".")
    return first + "." if len(findings) == 1 else f"{first}; and {len(findings) - 1} more matched block(s)."


def main(project: Path, out: Path) -> None:
    public = public_repos()
    lists = {k: [] for k in SLUGS}
    why = {k: Counter() for k in SLUGS}
    folders = [(d, False) for d in sorted(project.iterdir()) if (d / "forensic_review_rng").is_dir()]
    folders += [(d, True) for g in sorted(project.iterdir()) if g.is_dir() and not (g / "forensic_review_rng").is_dir()
                for d in sorted(g.iterdir()) if (d / "forensic_review_rng").is_dir()]
    # A paper moved into a group folder may still have a symlink at its old path: count each
    # real folder once, and as grouped when it really sits in a group.
    real = {}
    for folder, _ in folders:
        r = folder.resolve()
        real[r] = r.parent != project.resolve()
    for folder, grouped in sorted(real.items()):
        doc = json.loads((folder / "forensic_review_rng/findings.v2.json").read_text())
        meta = json.loads((folder / "metadata.json").read_text()) if (folder / "metadata.json").exists() else {}
        note_path = folder / "rng_triage.md"
        note = note_path.read_text(errors="replace") if note_path.exists() else ""
        t = triage(note)
        repo = next((d for d in sorted(folder.iterdir()) if (d / ".git").exists()), None)
        summary = fix_text((repo and readme_summary(repo)) or public_note(note))
        pm = doc.get("paper_metadata") or {}
        doi = meta.get("doi") or pm.get("doi")
        if not doi:
            continue
        pmcid = next((f["inputs"]["pmcid"] for f in doc["findings"] if (f.get("inputs") or {}).get("pmcid")), None)
        if not pmcid and repo:
            m = re.search(r"PMC\d+", repo.name)
            pmcid = m.group(0) if m else None
        citation = {"title": fix_text(meta.get("title") or doc.get("paper_title") or ""),
                    "authors": meta.get("authors") or pm.get("authors"),
                    "first_author": meta.get("first_author"),
                    "journal": meta.get("journal") or pm.get("journal"), "year": meta.get("year") or pm.get("year"),
                    "volume": meta.get("volume"), "issue": meta.get("issue"), "pages": meta.get("pages"),
                    "pmcid": pmcid}
        for kind, slug in SLUGS.items():
            mine = [f for f in doc["findings"] if kind_of(f) == kind]
            if not mine:
                continue
            good = [f for f in mine if ((f.get("computed") or {}).get("replay_kit") or {}).get("all_reproduced")]
            shown = [{"title": full_title(f), "location": fix_text(f.get("location") or ""),
                      "description": fix_text(f.get("description") or "")} for f in good]
            text = " ".join([summary or ""] + [x["title"] + " " + (x["description"] or "") for x in shown])
            reason = ("in a group folder" if grouped else
                      "no triage note" if not note else
                      "triage note has no category" if not t["category"] else
                      "category A" if t["category"] == "A" else
                      "not reproducible" if t["decision"] == "not reproducible" else
                      "screen artefact" if t["artefact"] != "no" else
                      "no fully reproduced block" if not good else
                      "wording check" if BANNED.search(text) else None)
            why[kind][reason or "eligible"] += 1
            repo_url = None
            if repo and repo.name in public:
                repo_url = f"https://github.com/Metascience-Observatory-Reproductions/{repo.name}"
            lists[kind].append({
                "doi": doi, "citation": citation, "source": slug.split(".")[1],
                "one_line": one_line(shown) if shown else None,
                "summary_md": summary if reason is None else None,
                "findings": shown if reason is None else [],
                "repo_url": repo_url, "ai_eligible": reason is None,
                "ai_review": {"category": t["category"], "model": t["model"], "decision": t["decision"],
                              "date": dt.date.fromtimestamp(note_path.stat().st_mtime).isoformat()}
                if note and t["category"] else None})
    out.mkdir(parents=True, exist_ok=True)
    for kind, slug in SLUGS.items():
        (out / f"{slug}.json").write_text(json.dumps(lists[kind], indent=1, ensure_ascii=False) + "\n")
        print(f"{slug}: {len(lists[kind])} papers; " +
              ", ".join(f"{n} {r}" for r, n in why[kind].most_common()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
