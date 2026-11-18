"""Make each reproduction README's `## Finding` code the complete, runnable program
(rngdetect/report/recipe_check.py), one repo at a time.

usage:
  python scripts/fix_recipes.py LIST_OR_REPO... [--model sonnet] [--ai-name NAME] [--no-push]
  python scripts/fix_recipes.py LIST_OR_REPO... --add-numpy-import    # mechanical: block only lacks the import

LIST is a text file of repo paths, one per line. For each repo whose block has a problem, an agent
(prompts/recipe_fix_agent.md) rewrites the block; it shares the one-agent lock with
run_repo_agents.py, so the two never run agents at the same time. The driver then requires that only
README.md (and a new generate.<ext>) changed, that the block passes recipe_check, and that the README
keeps its Important section; it commits and pushes. Anything else is left uncommitted and logged
for a person. Results: runs/recipe_fix/results.tsv.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from rngdetect.report import recipe_check  # noqa: E402
from rngdetect.report.important import add_important, has_important  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_repo_agents", HERE / "scripts" / "run_repo_agents.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

OUT = HERE / "runs" / "recipe_fix"
ALLOWED = {"README.md", "generate.py", "generate.m", "generate.R"}


def git(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, env=D.env())


def changed(repo: Path) -> list[str]:
    out = git(repo, "status", "--porcelain", "--untracked-files=all").stdout.splitlines()
    return [l[3:] for l in out if not l[3:].startswith(("sources/", "__pycache__/")) and "/__pycache__/" not in l]


def commit_push(repo: Path, files: list[str], msg: str, trailer: str, push: bool) -> str:
    git(repo, "add", "--", *files)
    c = git(repo, "commit", "-q", "-m", f"{msg}\n\n{trailer}", "--", *files)
    if c.returncode:
        return "commit failed: " + c.stderr.strip()[:150]
    if push and git(repo, "remote", "get-url", "origin").returncode == 0:
        p = git(repo, "push", "-q", "origin", "HEAD")
        return "committed, pushed" if p.returncode == 0 else "committed, PUSH FAILED " + p.stderr.strip()[-150:]
    return "committed"


def log(repo: Path, status: str, detail: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.tsv", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{repo.name}\t{status}\t{detail}\n")
    print(f"{repo.name}\t{status}\t{detail}", flush=True)


def fix_import(repo: Path, a) -> None:
    readme = repo / "README.md"
    text = readme.read_text(encoding="utf-8")
    lang, code = recipe_check.recipe(text)
    if lang != "python" or "import numpy as np" in code:
        return log(repo, "skip", "not a Python block lacking the import")
    new = text.replace("```python\n" + code, "```python\nimport numpy as np\n\n" + code, 1)
    if new == text:
        return log(repo, "skip", "block not found")
    readme.write_text(new, encoding="utf-8")
    left = recipe_check.problems(repo)
    if left:
        readme.write_text(text, encoding="utf-8")
        return log(repo, "skip", "still fails: " + left[0])
    log(repo, commit_push(repo, ["README.md"], "README: Finding code imports numpy, so it runs as it stands",
                          f"Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", a.push))


def fix_agent(repo: Path, a) -> None:
    problem = recipe_check.problems(repo)
    if not problem:
        return log(repo, "ok", "already complete")
    if changed(repo):
        return log(repo, "skip", "uncommitted changes before the agent: " + ", ".join(changed(repo)[:3]))
    scratch = OUT / "scratch" / repo.name
    scratch.mkdir(parents=True, exist_ok=True)
    prompt = (D.prompt_body("recipe_fix_agent.md").replace("{REPO}", str(repo)).replace("{SCRATCH}", str(scratch))
              .replace("{PROBLEM}", problem[0])) + D.RESOURCES
    rc, mins = D.claude(prompt, [repo, scratch], a.model, 3600, OUT / "logs" / f"{repo.name}.log")
    if rc == 75:
        return log(repo, "usage limit", "stopped")
    files = changed(repo)
    extra = [f for f in files if f not in ALLOWED]
    readme = repo / "README.md"
    if not has_important(readme.read_text(encoding="utf-8")):
        readme.write_text(add_important(readme.read_text(encoding="utf-8")), encoding="utf-8")
    left = recipe_check.problems(repo)
    if extra or left or "README.md" not in files:
        return log(repo, "NEEDS A PERSON", f"agent exit {rc}, {mins:.0f} min; "
                   + (f"other files changed: {extra[:4]}; " if extra else "")
                   + (f"still: {left[0]}" if left else "") + ("README unchanged" if "README.md" not in files else ""))
    status = commit_push(repo, files, "README: the Finding code is the complete program, runnable as it stands",
                         f"Co-Authored-By: {a.ai_name} <noreply@anthropic.com>", a.push)
    log(repo, status, f"{mins:.0f} min")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+", type=Path)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--ai-name", default="Claude Sonnet 5.5")
    ap.add_argument("--no-push", dest="push", action="store_false")
    ap.add_argument("--add-numpy-import", action="store_true")
    a = ap.parse_args()
    repos = []
    for t in a.targets:
        repos += [Path(l.strip()) for l in t.read_text().splitlines() if l.strip()] if t.is_file() else [t]
    for r in repos:
        if D.LIMITED.is_set():
            log(r, "not run", "usage limit reached earlier")
            continue
        (fix_import if a.add_numpy_import else fix_agent)(r.resolve(), a)


if __name__ == "__main__":
    main()
