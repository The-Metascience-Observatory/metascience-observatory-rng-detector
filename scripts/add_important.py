"""Put the "Important" notice (rngdetect/report/important.py) after the Paper section of every tracked README.md
in reproduction repos: the repo's own README, the replay kit's and any others.

usage: python scripts/add_important.py PATH... [--commit] [--push] [--trailer LINE]

Each PATH is a repo, a paper folder or a screen folder (searched three levels down for repos).
Without --commit the READMEs are only edited. With --commit only the READMEs are committed, and a
repo is skipped when one of them already has uncommitted changes or the repo has no commit yet (an
agent is still building it; the QA gate makes it add the notice). --push pushes repos that have an
`origin` remote; repos without one are pushed later by scripts/run_repo_agents.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rngdetect.report.important import add_important  # noqa: E402

TRAILER = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def repos_under(p: Path) -> list[Path]:
    if (p / ".git").exists():
        return [p]
    found = set()
    for pat in ("*/.git", "*/*/.git", "*/*/*/.git"):
        found.update(g.parent for g in p.glob(pat))
    return sorted(found)


def readmes(repo: Path) -> list[str]:
    out = git(repo, "ls-files", "--", "README.md", "*/README.md").stdout.split("\n")
    return [f for f in out if f and not f.startswith("sources/")]


def one(repo: Path, a) -> str:
    files = readmes(repo)
    if not files:
        return "skip: no tracked README.md"
    if a.commit:
        if git(repo, "rev-parse", "--verify", "HEAD").returncode != 0:
            return "skip: no commit yet"
        dirty = git(repo, "status", "--porcelain", "--", *files).stdout.strip()
        if dirty:
            return "skip: README has uncommitted changes"
    changed = []
    for f in files:
        p = repo / f
        old = p.read_text(encoding="utf-8")
        new = add_important(old)
        if new != old:
            p.write_text(new, encoding="utf-8")
            changed.append(f)
    status = f"{len(changed)} of {len(files)} README files updated"
    if changed and a.commit:
        git(repo, "add", "--", *changed)
        c = git(repo, "commit", "-m", f"README: Important notice after the Paper section\n\n{a.trailer}", "--", *changed)
        if c.returncode != 0:
            return status + " | COMMIT FAILED " + (c.stderr or c.stdout).strip()[:200]
        status += ", committed"
    if a.push and a.commit and git(repo, "remote", "get-url", "origin").returncode == 0:
        ahead = git(repo, "rev-list", "--count", "@{u}..HEAD")
        if ahead.returncode != 0 or ahead.stdout.strip() != "0":
            p = git(repo, "push", "origin", "HEAD")
            status += ", pushed" if p.returncode == 0 else " | PUSH FAILED " + p.stderr.strip()[-200:]
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--trailer", default=TRAILER)
    a = ap.parse_args()
    bad = 0
    for p in a.paths:
        for r in repos_under(p.resolve()):
            s = one(r, a)
            bad += "FAILED" in s
            print(f"{r}\t{s}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
