"""Add overlay figures (prompts/overlay_backfill_agent.md) to reproduction repos of PDF figure
findings that were built before the repo agent drew them.

usage:
  python scripts/backfill_overlays.py SCREEN_DIR [--parallel N] [--only NAME ...] [--push] [--dry-run]

For every paper folder of SCREEN_DIR (and its group subfolders) with a repo, a finding in the
article PDF and no committed overlays/figure_*_overlay.png, one agent writes make_overlays.py and
overlays/*.png and adds "## Figure overlays" to the README. The driver then requires that no
existing file other than README.md and requirements.txt changed, that every overlay PNG is shown
in the README and that the Important notice is intact; it commits, and runs the QA gate.
Anything else is left uncommitted for a person. With --parallel above 1 the agents do not take
the shared one-agent lock. Results: runs/overlay_backfill/results.tsv.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from rngdetect.report.important import has_important  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_repo_agents", HERE / "scripts" / "run_repo_agents.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

OUT = HERE / "runs" / "overlay_backfill"
TEMPLATE = "10.1002--acn3.51800"
MAY_CHANGE = {"README.md", "requirements.txt"}
PNG = re.compile(r"overlays/figure_[A-Za-z0-9]+_overlay\.png")
WRITE = threading.Lock()


def git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, env=D.env())


def repo_of(d: Path) -> Path | None:
    r = [g.parent for g in d.glob("*/.git")]
    return r[0] if len(r) == 1 else None


def pdf_finding(d: Path) -> bool:
    try:
        fj = json.loads((d / "forensic_review_rng" / "findings.v2.json").read_text())
    except (OSError, ValueError):
        return False
    return any(str((f.get("inputs") or {}).get("file", "")).lower().endswith(".pdf")
               and re.search(r"\b[xy] axis\b", str(f.get("location", ""))) for f in fj.get("findings", []))


def has_overlays(repo: Path) -> bool:
    return any(PNG.fullmatch(t) for t in git(repo, "ls-files").stdout.split())


def status(repo: Path) -> list[tuple[str, str]]:
    out = git(repo, "status", "--porcelain", "--untracked-files=all").stdout.splitlines()
    return [(l[:2], l[3:].strip('"')) for l in out
            if not l[3:].startswith(("sources/", "__pycache__/")) and "__pycache__/" not in l]


def log(repo: Path, state: str, detail: str = "") -> None:
    with WRITE:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "results.tsv", "a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{repo.name}\t{state}\t{detail}\n")
        print(f"{repo.name}\t{state}\t{detail}", flush=True)


def one(d: Path, a, template: Path) -> None:
    repo = repo_of(d)
    if D.LIMITED.is_set():
        return log(repo, "not run", "usage limit reached earlier")
    if status(repo):
        return log(repo, "skip", "uncommitted changes before the agent: " + ", ".join(f for _, f in status(repo)[:3]))
    scratch = OUT / "scratch" / d.name
    scratch.mkdir(parents=True, exist_ok=True)
    prompt = (D.prompt_body("overlay_backfill_agent.md").replace("{REPO}", str(repo)).replace("{PAPER_FOLDER}", str(d))
              .replace("{TEMPLATE}", str(template)).replace("{SCRATCH}", str(scratch))) + D.RESOURCES
    rc, mins = D.agent(prompt, [d, template, scratch], a.model, 45 * 60, OUT / "logs" / f"{d.name}.log")
    if rc == 75:
        return log(repo, "usage limit", "stopped")
    st = status(repo)
    if not st:
        tail = (OUT / "logs" / f"{d.name}.log").read_text(errors="replace")[-400:].replace("\n", " ")
        return log(repo, "NO OVERLAY", f"agent exit {rc}, {mins:.0f} min; {tail[-300:]}")
    files = [f for _, f in st]
    touched = [f for s, f in st if s != "??" and f not in MAY_CHANGE]
    pngs = [f for f in files if f.startswith("overlays/") and f.endswith(".png")]
    readme = (repo / "README.md").read_text(encoding="utf-8")
    shown = set(re.findall(r"!\[[^\]]*\]\((overlays/[^)\s]+)\)", readme))
    why = []
    if touched:
        why.append(f"existing files changed: {touched[:4]}")
    if "make_overlays.py" not in files or not any(PNG.fullmatch(f) for f in pngs):
        why.append("make_overlays.py or overlays/figure_<N>_overlay.png missing")
    if set(pngs) != shown:
        why.append(f"README shows {sorted(shown)[:4]}, folder has {pngs[:4]}")
    if not has_important(readme):
        why.append("Important notice changed")
    big = [f for f in pngs if (repo / f).stat().st_size > 2_500_000]
    if big:
        why.append(f"PNG over 2.5 MB: {big}")
    if why:
        return log(repo, "NEEDS A PERSON", f"agent exit {rc}, {mins:.0f} min; " + "; ".join(why))
    git(repo, "add", "--", *files)
    c = git(repo, "commit", "-q", "-m", "Figure overlays: which plotted points the generator reproduces\n\n"
            f"Co-Authored-By: {a.ai_name} <noreply@anthropic.com>", "--", *files)
    if c.returncode:
        return log(repo, "NEEDS A PERSON", "commit failed: " + c.stderr.strip()[:150])
    ok, out = D.gate(d, run=True)
    (OUT / "gate").mkdir(exist_ok=True)
    (OUT / "gate" / f"{d.name}.txt").write_text(out)
    state = "committed"
    if ok and a.push and git(repo, "remote", "get-url", "origin").returncode == 0:
        p = git(repo, "push", "-q", "origin", "HEAD")
        state = "committed, pushed" if p.returncode == 0 else "committed, PUSH FAILED " + p.stderr.strip()[-150:]
    bad = [l.strip() for l in out.splitlines() if l.strip().startswith("BAD")]
    log(repo, state + (", gate PASS" if ok else ", gate FAIL"), f"{len(pngs)} PNG, {mins:.0f} min"
        + ("; " + " | ".join(bad[:3]) if bad else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("screen", type=Path)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--ai-name", default="Claude Sonnet 5.5")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.screen = a.screen.resolve()
    template = repo_of(next(d for d in D.folders(a.screen) if d.name == TEMPLATE))
    todo = [d for d in D.folders(a.screen) if repo_of(d) and pdf_finding(d) and not has_overlays(repo_of(d))
            and (not a.only or d.name in a.only)]
    print(f"{len(todo)} repos to backfill", flush=True)
    if a.dry_run:
        print(*[f"  {d.name}" for d in todo], sep="\n")
        return
    if a.parallel > 1:
        D.ONE_AT_A_TIME = False
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda d: one(d, a, template), todo))


if __name__ == "__main__":
    main()
