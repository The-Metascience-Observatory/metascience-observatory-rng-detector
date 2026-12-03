"""QA gate for one paper folder of rng_europepmc_screen: its triage note and, if it has one, its
reproduction repo, against the layout rules in prompts/reproduction_repo_agent.md.

usage: python scripts/check_repo.py PAPER_FOLDER [--no-run]

Prints one line per check (ok / BAD / warn) and exits 1 if any check is BAD. --no-run skips
running the replay scripts.
"""
import glob
import json
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rngdetect.report import recipe_check  # noqa: E402
from rngdetect.report.important import has_important, without_important  # noqa: E402
from rngdetect.sources.jats_tables import fix_text  # noqa: E402

F = Path(sys.argv[1]).resolve()
RUN = "--no-run" not in sys.argv
bad, warn = [], []


def check(ok, what, level="BAD"):
    print(f"  {'ok  ' if ok else level + ' '} {what}")
    if not ok:
        (bad if level == "BAD" else warn).append(what)


def norm(s):
    s = unicodedata.normalize("NFKC", fix_text(s))
    for a, b in (("−", "-"), ("–", "-"), ("—", "-"), ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def run(cmd, cwd):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=900,
                           env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return r.returncode, ((r.stdout.strip().splitlines() or [r.stderr.strip()[-200:]])[-1])[:160]


print("folder:", F.name)
triage = F / "rng_triage.md"
check(triage.exists(), "rng_triage.md exists")
decision = None
if triage.exists():
    t = triage.read_text()
    m = re.search(r"^\**Category\**:?\**\s*([ABC])\b", t, re.M | re.I)
    check(bool(m), "triage note states 'Category: A/B/C'")
    m = re.search(r"^\**Decision\**:?\**\s*(repo|note only|not reproducible|pending)", t, re.M | re.I)
    check(bool(m), "triage note states 'Decision: repo / note only / not reproducible / pending'")
    decision = m.group(1).lower() if m else None

repos = [g.parent for g in sorted(F.glob("*/.git"))]
check(len(repos) <= 1, f"at most one repo ({len(repos)} found)")
if decision == "repo":
    check(len(repos) == 1, "decision is 'repo' and a repo exists")
elif decision and decision != "pending" and repos:
    check(False, f"decision is '{decision}' but a repo exists")

xml = next(iter(sorted(glob.glob(str(F / "*.xml")))), None)
article = norm(" ".join(ET.parse(xml).getroot().itertext())) if xml else ""

for R in repos:
    print("repo:", R.name)
    check(re.fullmatch(r"[A-Za-z0-9]+(-[A-Za-z0-9]+)*-(19|20)\d\d-PMC\d+-" + re.escape(F.name) + r"-[a-z0-9]+(-[a-z0-9]+){0,4}", R.name)
          is not None and len(R.name) <= 100, "repo name <Journal>-<year>-PMC<id>-<paper folder>-<up to 5 words>, at most 100 characters")
    full = (R / "README.md").read_text() if (R / "README.md").exists() else ""
    check(has_important(full), "README has the '## Important' notice, unchanged, between Paper and the next "
          "section (scripts/add_important.py REPO puts it there)")
    kit_readme = R / "rngdetect_replay_kit" / "README.md"
    check(not kit_readme.exists() or has_important(kit_readme.read_text()),
          "replay kit README has the '## Important' notice")
    readme = without_important(full)     # the write-up itself, for the checks below
    lines = readme.splitlines()
    check(bool(lines) and lines[0].startswith('# Reproducing data in "')
          and lines[0].endswith('" with a random number generator'), "title format")
    check(bool(re.search(r"^## Summary|^\*\*Summary", readme, re.M)) or
          (len(lines) > 3 and any(l.startswith("- ") for l in lines[1:12])), "summary bullets under the title")
    check("Found with `rngdetect` version" in readme, "rngdetect version line")
    check(not re.search(r"^#+ How it was found", readme, re.M | re.I), "no 'how it was found' section")
    check(bool(lines) and lines[-1].startswith("**Funding stated"), "funding statement is the last line")
    check("federal funder" not in readme.lower(), "no 'federal funder' wording")
    check("prepared with AI assistance (" in readme, "About text with the AI-assistance line")
    check(not re.search(r"\b(fabricat\w*|fraud\w*|fake\w*|misconduct)\b", readme, re.I), "no loaded words")
    check("<!-- rngdetect-kit:start -->" in readme and (R / "rngdetect_replay_kit").is_dir(),
          "replay kit backfilled (scripts/backfill_repo_kits.py --paper)")
    counted = re.sub(r"<!-- rngdetect-kit:start -->.*?<!-- rngdetect-kit:end -->", "", readme, flags=re.S)
    counted = re.sub(r"^## Figure overlays\n.*?(?=^## )", "", counted, flags=re.S | re.M)   # images and their credit lines
    counted = re.sub(r"^## Blocks by seed\n.*?(?=^## )",                    # generated table rows
                     lambda m: "\n".join(x for x in m.group(0).splitlines() if not x.startswith("|")),
                     counted, flags=re.S | re.M)
    fin = recipe_check.recipe(counted)                                       # the Finding program:
    if fin:                                                                  # capped at 100 lines instead
        counted = counted.replace(fin[1], "", 1)
    words = len(counted.split())
    recipe = recipe_check.problems(R, run_code=RUN)
    check(not recipe, "Finding code is the complete program and runs as it stands" + (f": {recipe[0]}" if recipe else ""))
    check(words <= 2000, f"README length {words} words (target about 1,800, limit 2,200)", "BAD" if words > 2200 else "warn")
    widest = max([l.count("|") - 1 for l in lines if l.startswith("|") and "rngdetect-kit" not in l] + [0])
    check(widest <= 12, f"widest markdown table {widest} columns (target about 10)", "warn")
    check(not (R / ".github").exists(), "no .github/")
    gi = (R / ".gitignore").read_text() if (R / ".gitignore").exists() else ""
    check("sources/" in gi, ".gitignore has sources/")
    tracked = subprocess.run(["git", "-C", str(R), "ls-files"], capture_output=True, text=True).stdout.split()
    check(not [t for t in tracked if t.startswith("sources/")], "nothing under sources/ is tracked")
    runfiles = [t for t in tracked if re.search(r"(^|/)([^/]*run_meta[^/]*\.json|[^/]*\.log|[^/]*_log\.txt|log\.txt)$", t)
                and not t.startswith("rngdetect_replay_kit/")]
    check(not runfiles, "no run logs or run_meta files tracked (gitignore them)"
          + (f": {', '.join(runfiles[:4])}" if runfiles else ""))
    for f in ("README.md", "replay.py", "compare.csv", "requirements.txt", ".gitignore"):
        check(f in tracked, f"{f} committed")
    status = subprocess.run(["git", "-C", str(R), "status", "--porcelain"], capture_output=True, text=True).stdout
    check(not status.strip(), "working tree clean (everything committed)")
    log = subprocess.run(["git", "-C", str(R), "log", "--format=%B"], capture_output=True, text=True).stdout
    check("Co-Authored-By:" in log or "Prepared with AI assistance" in log, "commit trailer present")
    emails = set(subprocess.run(["git", "-C", str(R), "log", "--format=%ae%n%ce"], capture_output=True, text=True).stdout.split())
    personal = sorted(e for e in emails if not re.search(r"@users\.noreply\.github\.com$|^noreply@anthropic\.com$|"
                                                          r"@example\.(com|invalid)$|@localhost$", e))
    check(not personal, "commits use the GitHub username address only (no personal email)"
          + (f": {len(personal)} other address(es) in the history" if personal else ""))
    # Run logs and local paths: not needed to reproduce anything, and they show this machine's
    # folders. The same rules as scripts/fix_repo_identity.py, which removes them from a history.
    logs = re.compile(r"(^|/)(run_meta[^/]*\.json|[^/]*run_meta\.json|[^/]*screen[^/]*log[^/]*|[^/]*stdout[^/]*\.txt|[^/]*\.log)$", re.I)
    ever = subprocess.run(["git", "-C", str(R), "log", "--all", "--name-only", "--format="], capture_output=True,
                          text=True).stdout.split("\n")
    logged = sorted({f for f in ever if f and logs.search(f)})
    check(not logged, "no run logs or run_meta files committed, now or earlier"
          + (f": {', '.join(logged[:4])}" if logged else ""))
    local = subprocess.run(["git", "-C", str(R), "log", "--all", "-G", r"(/home/|/media/|/Users/|/mnt/|Dropbox/)",
                            "--name-only", "--format="], capture_output=True, text=True).stdout.split()
    local = sorted(set(local) - set(logged))
    check(not local, "no absolute local paths in committed files, now or earlier (write <repo>/... instead)"
          + (f": {', '.join(local[:4])}" if local else ""))
    remote = subprocess.run(["git", "-C", str(R), "remote", "-v"], capture_output=True, text=True).stdout
    check(not remote.strip() or "Metascience-Observatory-Reproductions" in remote, "remote, if any, is the reproductions org")
    if (R / "compare.csv").exists():
        head = (R / "compare.csv").read_text(encoding="utf-8", errors="replace").splitlines()[0].lower()
        check("published" in head and "generated" in head and "diff" in head, "compare.csv has published/generated/diff")
        check(not re.search(r"(^|,|_)match(,|$)", head), "compare.csv has no match column")
    # PDF figure findings (plotted points: location "Page N, x axis" or "y axis"; a table typeset in
    # the PDF is "column axis"): an overlay image per figure, each one shown in the README
    try:
        fj = json.loads((F / "forensic_review_rng" / "findings.v2.json").read_text())
        pdf_finding = any(str((f.get("inputs") or {}).get("file", "")).lower().endswith(".pdf")
                          and re.search(r"\b[xy] axis\b", str(f.get("location", "")))
                          for f in fj.get("findings", []))
    except (OSError, ValueError):
        pdf_finding = False
    if pdf_finding:
        pngs = [t for t in tracked if re.fullmatch(r"overlays/figure_[A-Za-z0-9]+_overlay\.png", t)]
        check("make_overlays.py" in tracked and bool(pngs),
              "PDF figure finding: make_overlays.py and overlays/figure_<N>_overlay.png committed")
        shown = set(re.findall(r"!\[[^\]]*\]\((overlays/[^)\s]+)\)", readme))
        unshown = [t for t in tracked if t.startswith("overlays/") and t.endswith(".png") and t not in shown]
        check(bool(pngs) and not unshown, "every overlay image is shown in the README (![...](overlays/...))"
              + (f": missing {', '.join(unshown[:4])}" if unshown else ""))
        check(not [s for s in shown if s not in tracked], "every overlay image the README shows is committed")
    own = [p for p in R.glob("*.py")]
    check(not any(re.search(r"^\s*(import|from)\s+rngdetect", p.read_text(), re.M) for p in own),
          "no repo script imports rngdetect")
    # quotations: "..." spans of 30+ characters must be in the article XML (supplementary quotes
    # and section titles can legitimately miss: a warning, listed for a person to look at)
    flat = readme.replace("\n", " ")
    quotes = re.findall(r'`"(.{30,}?)"`', flat)
    rest = re.sub(r"`[^`]*`", " ", flat)
    quotes += re.findall(r'(?:^|[\s(—:])"([^"]{30,}?)"(?=[\s.,;:)]|$)', rest)
    missing = []
    for q in quotes:
        parts = [p for p in (x.strip() for x in re.split(r"\.\.\.|…|\[[^\]]*\]", norm(q))) if len(p) >= 12]
        if parts and not all(p in article for p in parts):
            missing.append(q)
    check(not missing, f"{len(quotes) - len(missing)} of {len(quotes)} quotations found in the article XML", "warn")
    for q in missing[:6]:
        print("       not in XML:", q[:140])
    if RUN:
        for f, cmd in (("replay.py", ["python3", "replay.py"]), ("checks.py", ["python3", "checks.py"]),
                       ("replay.m", ["octave", "--no-gui", "--quiet", "replay.m"]), ("replay.R", ["Rscript", "replay.R"])):
            if (R / f).exists():
                rc, last = run(cmd, R)
                check(rc == 0, f"{f}: exit {rc} | {last}")
        if (R / "rngdetect_replay_kit/replay.py").exists():
            rc, last = run(["python3", "replay.py"], R / "rngdetect_replay_kit")
            print(f"  info rngdetect_replay_kit/replay.py: exit {rc} | {last}")
        # The replays rewrite tracked outputs (compare.csv). Put them back, but only in a tree that was
        # clean before: in a dirty one this would also throw away the author's uncommitted edits.
        if not status.strip():
            subprocess.run(["git", "-C", str(R), "checkout", "--", "."], capture_output=True)

print(f"RESULT: {'FAIL' if bad else 'PASS'} ({len(bad)} bad, {len(warn)} warnings)")
sys.exit(1 if bad else 0)
