"""Build a paper's reproduction repo again in stages, in a work folder, leaving the existing repo untouched.

usage:
  python scripts/redo_repos.py LIST --out RUN_DIR [--blind LIST2] [--parallel N] [--model claude-opus-5-5]
                               [--ai-name "Claude Opus 5.5"] [--stages ACE] [--only NAME ...] [--note TEXT]

LIST: paper folders, one per line (folders with `Verdict: finding` and a repo). For each, RUN_DIR
gets `work/<paper folder name>/`, a stand-in for the paper folder (the article files linked, the
screen's findings copied) in which the new repo is built, and `old/<name>/`, a copy of the existing
repo's tracked files for the agent to consult (not for folders named in --blind LIST2).

Stages (Dan, 2026-12-14: one job per agent, the search and the scoring done by scripts):
  A  recipe agent (prompts/repo_recipe_agent.md): scripts, claims.csv, recipe.md; uses
     scripts/extend_search.py for anything beyond the screen's own match
  B  scripts/score_repo.py (chance.json)
  C  write-up agent (prompts/repo_writeup_agent.md): README.md; then the kit, the Important notice,
     the chance section, the commit and the QA gate, all by script
  D  overlay agent (prompts/overlay_backfill_agent.md) for PDF figure findings, before the commit
  E  check agent (prompts/repo_check_agent.md), which has not seen A or C: check.json

Nothing is pushed and nothing outside RUN_DIR is written, unless `--push-org ORG` is given: then a repo that passes the gate is pushed to that GitHub organisation as PRIVATE (`<name>-2` when the name is taken). Results: RUN_DIR/results.jsonl, logs in
RUN_DIR/logs/. Agents share the slots of scripts/run_repo_agents.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

_spec = importlib.util.spec_from_file_location("run_repo_agents", HERE / "scripts" / "run_repo_agents.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

WRITE = threading.Lock()
OVERLAY_TEMPLATE = "10.1002--acn3.51800"
NEEDED = ("replay.py", "compare.csv", "claims.csv", "recipe.md")
GITIGNORE = ("# third-party documents kept for local reference only, not for redistribution\nsources/\n"
             "# run records and logs: kept locally, not published\n*run_meta*.json\n*.log\n*_log.txt\nlog.txt\n__pycache__/\n")


def old_repo(paper: Path) -> Path | None:
    return next((g.parent for g in sorted(paper.glob("*/.git"))), None)


def between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i)].rstrip()


def outline_parts() -> tuple[str, str]:
    """The Files table (with the compare.csv rules) and the README outline of the live repo prompt."""
    t = D.prompt_body("reproduction_repo_agent.md")
    return between(t, "**Files:**", "**Overlay figures"), between(t, "**`README.md` outline**", "## Step 4")


def setup(paper: Path, out: Path, blind: bool) -> tuple[Path, Path, Path | None]:
    """(stand-in paper folder, new repo folder, copy of the old repo or None)."""
    old = old_repo(paper)
    work = out / "work" / paper.name
    repo = work / old.name
    if not work.exists():
        work.mkdir(parents=True)
        for p in sorted(paper.iterdir()):
            if p == old or p.name in ("drafts", "forensic_review_rng") or p.name.startswith("."):
                continue
            (work / p.name).symlink_to(p)
        shutil.copytree(paper / "forensic_review_rng", work / "forensic_review_rng")
    (repo / "sources").mkdir(parents=True, exist_ok=True)
    for p in (old / "sources").glob("*.pdf") if (old / "sources").is_dir() else []:
        if not (repo / "sources" / p.name).exists():
            shutil.copy2(p, repo / "sources" / p.name)
    ref = None
    if not blind:
        ref = out / "old" / paper.name
        if not ref.exists():
            ref.mkdir(parents=True)
            files = subprocess.run(["git", "-C", str(old), "ls-files", "-z"], capture_output=True, text=True).stdout.split("\0")
            for f in filter(None, files):
                if (old / f).is_file():
                    (ref / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old / f, ref / f)
    return work, repo, ref


def run(cmd: list[str], cwd: Path, timeout: int = 1800) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=D.env())
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    return r.returncode, (r.stdout + r.stderr).strip()[-3000:]


def pdf_figure_finding(work: Path) -> bool:
    try:
        fj = json.loads((work / "forensic_review_rng" / "findings.v2.json").read_text())
    except (OSError, ValueError):
        return False
    return any(str((f.get("inputs") or {}).get("file", "")).lower().endswith(".pdf")
               and re.search(r"\b[xy] axis\b", str(f.get("location", ""))) for f in fj.get("findings", []))


def record(out: Path, row: dict) -> None:
    with WRITE, open(out / "results.jsonl", "a") as fh:
        fh.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}) + "\n")
    D.log(f"{row['paper']}: {row.get('stage')} {row.get('status')} {row.get('detail', '')}"[:300])


def person_note(a) -> str:
    """A person's decision for this run (--note), given to the recipe, write-up and check agents;
    it overrides the prompt where they disagree (Dan, 2026-12-21: pdig.0001050, S3 is the finding)."""
    return f"\n\n## A person's decision for this paper\n\n{a.note.strip()}\n" if a.note else ""


def one(paper: Path, a, blind: bool) -> None:
    out, name = a.out, paper.name
    if old_repo(paper) is None:
        return record(out, {"paper": name, "stage": "setup", "status": "skipped", "detail": "no repo"})
    work, repo, ref = setup(paper, out, blind)
    logs = out / "logs"
    files_part, outline = outline_parts()
    row = {"paper": name, "blind": blind, "repo": str(repo)}

    if "A" in a.stages and not all((repo / f).exists() for f in NEEDED):
        hint = (f"The existing repo's files are at `{ref}` (read only). Treat them as a hint, not as the answer: "
                "start from the paper, the supplementary files and `findings.v2.json`." if ref else
                "There is no earlier repo to consult: work from the paper, the supplementary files and `findings.v2.json`.")
        prompt = (D.prompt_body("repo_recipe_agent.md").replace("{PAPER_FOLDER}", str(work)).replace("{REPO}", str(repo))
                  .replace("{OLD_REPO}", hint).replace("{FILES}", files_part)) + D.RESOURCES + person_note(a)
        rc, mins = D.agent(prompt, [work, paper] + ([ref] if ref else []), a.model, D.REPO_TIMEOUT, logs / f"A_{name}.log")
        if rc == 75:
            return record(out, {**row, "stage": "A", "status": "usage limit"})
        missing = [f for f in NEEDED if not (repo / f).exists()]
        record(out, {**row, "stage": "A", "status": "failed" if missing else "done", "minutes": round(mins, 1),
                     "detail": f"missing {missing}" if missing else ""})
        if missing:
            return

    if "B" in a.stages or "C" in a.stages:
        rc, tail = run([D.PY, "replay.py"], repo)
        if rc:
            return record(out, {**row, "stage": "B", "status": "failed", "detail": f"replay.py exit {rc}: {tail[-300:]}"})
        rc, tail = run([D.PY, "scripts/score_repo.py", str(repo), "--no-readme"], HERE)
        record(out, {**row, "stage": "B", "status": "failed" if rc else "done", "detail": tail.splitlines()[-1] if tail else ""})
        if rc:
            return

    if "C" in a.stages and not (repo / ".git").exists():
        prompt = (D.prompt_body("repo_writeup_agent.md").replace("{PAPER_FOLDER}", str(work)).replace("{REPO}", str(repo))
                  .replace("{README_OUTLINE}", outline).replace("{AI_NAME}", a.ai_name)) + D.RESOURCES + person_note(a)
        last = out / "gate" / f"{name}.txt"
        for attempt in (1, 2):
            p = prompt if attempt == 1 else prompt + ("\n\n## Earlier attempt\n\nThe README is written but the QA gate failed:\n\n```\n"
                                                    + last.read_text()[-3500:] + "\n```\nFix every BAD line that concerns README.md.")
            rc, mins = D.agent(p, [work, paper], a.model, D.REPO_TIMEOUT, logs / f"C_{name}.log")
            if rc == 75:
                return record(out, {**row, "stage": "C", "status": "usage limit"})
            if not (repo / "README.md").exists():
                return record(out, {**row, "stage": "C", "status": "failed", "detail": "no README.md"})
            if attempt == 1 and "D" in a.stages and pdf_figure_finding(work) and not list(repo.glob("overlays/figure_*_overlay.png")):
                tfolder = next((s / OVERLAY_TEMPLATE for s in paper.parent.parent.iterdir()
                                if (s / OVERLAY_TEMPLATE).is_dir()), None)
                tdir = old_repo(tfolder) if tfolder else None
                scratch = out / "scratch" / name
                scratch.mkdir(parents=True, exist_ok=True)
                op = (D.prompt_body("overlay_backfill_agent.md").replace("{REPO}", str(repo)).replace("{PAPER_FOLDER}", str(work))
                      .replace("{TEMPLATE}", str(tdir)).replace("{SCRATCH}", str(scratch))) + D.RESOURCES
                D.agent(op, [work, paper, scratch] + ([tdir] if tdir else []), a.model, D.REPO_TIMEOUT, logs / f"D_{name}.log")
            if not (repo / ".gitignore").exists():
                (repo / ".gitignore").write_text(GITIGNORE)
            msg = "Reproduction repo, rebuilt in stages" if attempt == 1 else "README: QA gate fixes"
            steps = [(["git", "init", "-q", "-b", "main"], repo)] if not (repo / ".git").exists() else []
            steps += [([D.PY, "scripts/backfill_repo_kits.py", str(work.parent), "--paper", str(work)], HERE),
                      (["git", "add", "-A"], repo),      # add_important edits tracked READMEs only
                      ([D.PY, "scripts/add_important.py", str(repo)], HERE),
                      ([D.PY, "scripts/score_repo.py", str(repo)], HERE),
                      (["git", "add", "-A"], repo),
                      (["git", "commit", "-q", "-m", f"{msg}\n\n{D.trailer('claude', a.ai_name)}"], repo)]
            with open(logs / f"steps_{name}.log", "a") as fh:
                for cmd, cwd in steps:
                    src, tail = run(cmd, cwd)
                    fh.write(f"--- attempt {attempt}: {' '.join(cmd[:3])} -> exit {src}\n{tail[-800:]}\n")
            ok, text = D.gate(work, run=True)
            last.parent.mkdir(exist_ok=True)
            last.write_text(text)
            record(out, {**row, "stage": "C", "status": "gate PASS" if ok else "gate FAIL", "attempt": attempt,
                         "minutes": round(mins, 1), "detail": "" if ok else "; ".join(l.strip() for l in text.splitlines() if " BAD " in f" {l} ")[:400]})
            if ok:
                break

    if "E" in a.stages and (repo / "README.md").exists():
        scratch = out / "check" / name
        scratch.mkdir(parents=True, exist_ok=True)
        if not (scratch / "check.json").exists():
            prompt = (D.prompt_body("repo_check_agent.md").replace("{REPO}", str(repo)).replace("{PAPER_FOLDER}", str(work))
                      .replace("{SCRATCH}", str(scratch))) + D.RESOURCES + person_note(a)
            rc, mins = D.agent(prompt, [work, paper, scratch], a.model, D.TRIAGE_TIMEOUT, logs / f"E_{name}.log")
            if rc == 75:
                return record(out, {**row, "stage": "E", "status": "usage limit"})
        try:
            from rngdetect.report import stage_audit
            chk = json.loads((scratch / "check.json").read_text())
            audit_errs = stage_audit.validate_check_json(chk)
            if audit_errs:
                record(out, {**row, "stage": "E", "status": "incomplete",
                             "detail": "; ".join(audit_errs)[:300]})
            else:
                record(out, {**row, "stage": "E", "status": chk.get("verdict", "?"),
                             "detail": str(chk.get("notes", ""))[:300]})
        except (OSError, ValueError):
            record(out, {**row, "stage": "E", "status": "failed", "detail": "no check.json"})

    if a.push_org and (repo / ".git").exists():
        ok, text = D.gate(work, run=False)
        if not ok:
            return record(out, {**row, "stage": "P", "status": "not pushed", "detail": "gate fails"})
        status, url = push(repo, out, name, a.push_org)
        record(out, {**row, "stage": "P", "status": status, "detail": url})


def push(repo: Path, out: Path, paper: str, org: str) -> tuple[str, str]:
    """Create a PRIVATE GitHub repo in `org` and push `repo` to it (only with `--push-org`). A repo stays
    private until the website export makes it public. When the name is already taken (a rebuild of
    a repo that exists), the push goes to `<name>-2`, also private, and the existing repo is not
    touched. Run by the driver only, after the gate passed."""
    if subprocess.run(["git", "-C", str(repo), "remote", "get-url", "origin"], capture_output=True).returncode == 0:
        return "has remote", subprocess.run(["git", "-C", str(repo), "remote", "get-url", "origin"],
                                            capture_output=True, text=True).stdout.strip()
    full = f"{org}/{repo.name}"
    if subprocess.run(["gh", "repo", "view", full], capture_output=True).returncode == 0:
        full += "-2"
        if subprocess.run(["gh", "repo", "view", full], capture_output=True).returncode == 0:
            return "exists on GitHub", f"https://github.com/{full}"
    title = next((l for l in (repo / "README.md").read_text(errors="replace").splitlines() if l.startswith("# ")), "# ")[2:]
    c = subprocess.run(["gh", "repo", "create", full, "--private", "--description", title[:350], "--source", str(repo),
                        "--remote", "origin", "--push"], capture_output=True, text=True, timeout=600)
    if c.returncode != 0:
        return "push error", (c.stderr or c.stdout).strip().replace("\n", " ")[:200]
    v = subprocess.run(["gh", "repo", "view", full, "--json", "visibility", "-q", ".visibility"],
                       capture_output=True, text=True).stdout.strip()
    url = f"https://github.com/{full}"
    with D.LOCK, open(out / "pushes.tsv", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{paper}\t{url}\t{v}\n")
    return ("pushed private" if v == "PRIVATE" else f"VISIBILITY {v}"), url


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--blind", type=Path)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--ai-name", default="Claude Opus 5.5")
    ap.add_argument("--stages", default="ABCDE")
    ap.add_argument("--push-org", default="", metavar="ORG",
                    help="off by default: push each gate-passing repo to this GitHub organisation as a PRIVATE repo (needs `gh` signed in)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--note", default="", help="a person's decision, appended to the A, C and E prompts (overrides them)")
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    papers = [Path(l.strip()) for l in a.list.read_text().splitlines() if l.strip() and not l.startswith("#")]
    blind = {Path(l.strip()).name for l in a.blind.read_text().splitlines() if l.strip()} if a.blind else set()
    if a.only:
        papers = [p for p in papers if p.name in a.only]

    def guarded(p: Path) -> None:
        if D.LIMITED.is_set():
            return record(a.out, {"paper": p.name, "stage": "-", "status": "not run", "detail": "usage limit reached earlier"})
        try:
            one(p.resolve(), a, p.name in blind)
        except Exception as e:                     # one paper's failure must not stop the others
            record(a.out, {"paper": p.name, "stage": "-", "status": "error", "detail": repr(e)[:300]})

    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        list(ex.map(guarded, papers))


if __name__ == "__main__":
    main()
