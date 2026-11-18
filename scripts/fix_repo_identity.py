"""Make reproduction repos safe to publish: every commit by delton137's GitHub noreply address,
and (with --paths) no local paths or run logs anywhere in the history.

usage:
  python scripts/fix_repo_identity.py [PAPER_ROOT_OR_REPO ...]            # dry run: list what it would fix
  python scripts/fix_repo_identity.py --apply [--paths] [--limit N] ...   # fix them

With no paths it looks under the rng_europepmc_screen* projects in forensic_metascience_papers.

What --apply does to each repo that needs it (a dirty working tree is skipped, never touched):
  1. backs it up: `git bundle create <backup>/<name>-<stamp>.bundle --all` (outside Dropbox);
  2. rewrites the history with `git filter-branch`: any author or committer whose email is not a
     @users.noreply.github.com address becomes IDENTITY; with --paths, run logs and run_meta files
     are removed from every commit and absolute local paths in text files are rewritten as
     <repo>/..., <paper>/... or <local path>. Without --paths the trees are checked unchanged;
  3. drops the old objects from the local repo (refs/original, reflog, gc);
  4. if the repo has a GitHub remote in ORG and GitHub says it is PRIVATE: deletes the GitHub repo,
     recreates it PRIVATE with the same name and description, pushes everything, and checks that
     GitHub reports it PRIVATE. Deleting and recreating, not force-pushing, so no old commit stays
     reachable on GitHub. A public repo, or one outside ORG, is refused.
Every result is appended to runs/repo_agents/identity_fixes.tsv.

Deleting needs GitHub's repository-administration right. Give it for this org only: a
fine-grained personal access token with resource owner Metascience-Observatory-Reproductions,
"All repositories", Administration: Read and write, saved (and nothing else) in TOKEN_FILE with mode
600. The script passes it to `gh` alone, as GH_TOKEN; git pushes use your usual login. Without the
file, `gh` uses its own login, which needs the delete_repo scope.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ORG = "Metascience-Observatory-Reproductions"
IDENTITY = ("delton137", "7319436+delton137@users.noreply.github.com")
NOREPLY = "@users.noreply.github.com"
PAPERS = Path("/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers")
BACKUP = Path(os.environ.get("FIX_REPO_BACKUP", Path.home() / "metascience_repo_backups"))
LOG = HERE / "runs" / "repo_agents" / "identity_fixes.tsv"
GH = os.environ.get("FIX_REPO_GH", "gh")   # tests point this at a fake
TOKEN_FILE = Path(os.environ.get("FIX_REPO_TOKEN_FILE",
                                 Path.home() / ".config" / "metascience" / "github_reproductions_admin_token"))

# A run log or run_meta file: not needed to reproduce anything, and it records local paths.
LOG_FILE = re.compile(r"(^|/)(run_meta[^/]*\.json|[^/]*run_meta\.json|[^/]*screen[^/]*log[^/]*|[^/]*stdout[^/]*\.txt|[^/]*\.log)$",
                      re.I)
LOCAL_PATH = re.compile(r"(?:/home/|/media/|/Users/|/mnt/|[A-Z]:\\\\?Users\\\\?)[^\s\"'<>|,;)\]}]*")


def git(repo: Path, *args: str, check: bool = True, env: dict | None = None) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: {(r.stderr or r.stdout).strip()[:400]}")
    return r.stdout


def gh(*args: str) -> subprocess.CompletedProcess:
    """`gh`, with the org-only admin token when TOKEN_FILE holds one (never printed)."""
    env = dict(os.environ)
    if TOKEN_FILE.is_file():
        if TOKEN_FILE.stat().st_mode & 0o077:
            raise RuntimeError(f"{TOKEN_FILE} is readable by others; run: chmod 600 {TOKEN_FILE}")
        env["GH_TOKEN"] = TOKEN_FILE.read_text().strip()
    return subprocess.run([GH, *args], capture_output=True, text=True, timeout=300, env=env)


# ------------------------------------------------------------------------------------- findings

def emails(repo: Path) -> set[str]:
    return set(git(repo, "log", "--all", "--format=%ae%n%ce").split())


def log_files(repo: Path) -> set[str]:
    """Run logs tracked at any point in the history."""
    names = git(repo, "log", "--all", "--name-only", "--format=").split("\n")
    return {n for n in names if n and LOG_FILE.search(n)}


def path_files(repo: Path) -> set[str]:
    """Files whose history adds or removes a line with an absolute local path."""
    out = git(repo, "log", "--all", "-G", r"(/home/|/media/|/Users/|/mnt/|Dropbox/)", "--name-only", "--format=")
    return {n for n in out.split("\n") if n}


def pending_file(repo: Path) -> Path:
    """Written after a local rewrite, removed once GitHub has the new history: a rerun after a
    failed GitHub step finishes the job instead of seeing a clean local repo and skipping it."""
    return repo / ".git" / "fix_repo_identity_pending.json"


def problems(repo: Path, paths: bool) -> dict:
    bad = sorted(e for e in emails(repo) if not e.endswith(NOREPLY))
    p = {"emails": bad}
    if pending_file(repo).exists():
        p["github_not_yet_recreated"] = True
    if paths:
        p["log_files"] = sorted(log_files(repo))
        p["path_files"] = sorted(path_files(repo) - set(p["log_files"]))
    return p


def needs_fix(p: dict) -> bool:
    return any(p.values())


def find_repos(roots: list[Path]) -> list[Path]:
    out = []
    for root in roots:
        if (root / ".git").exists():
            out.append(root)
            continue
        out += [g.parent for g in sorted(root.glob("*/*/.git"))] + [g.parent for g in sorted(root.glob("*/.git"))]
    return sorted(set(out))


# ------------------------------------------------------------------------------------- the fix

def tree_filter_step(repo_name: str, paper_name: str) -> None:
    """Run by filter-branch inside each commit's checkout (cwd): delete run logs, rewrite paths."""
    root = Path.cwd()
    for f in sorted(root.rglob("*")):
        if not f.is_file() or ".git" in f.parts:
            continue
        rel = f.relative_to(root).as_posix()
        if LOG_FILE.search(rel):
            f.unlink()
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue    # binary: left alone
        new = relativize(text, repo_name, paper_name)
        if new != text:
            f.write_text(new, encoding="utf-8")


def relativize(text: str, repo_name: str, paper_name: str) -> str:
    def one(m: re.Match) -> str:
        p = m.group(0).replace("\\\\", "/").replace("\\", "/")
        for name, label in ((repo_name, "<repo>"), (paper_name, "<paper>")):
            i = p.find(f"/{name}")
            if i >= 0 and (len(p) == i + len(name) + 1 or p[i + len(name) + 1] == "/"):
                return label + p[i + len(name) + 1:]
        return "<local path>"
    return LOCAL_PATH.sub(one, text)


ENV_FILTER = f"""
case "$GIT_AUTHOR_EMAIL" in *{NOREPLY}) ;; *) GIT_AUTHOR_NAME={shlex.quote(IDENTITY[0])}; GIT_AUTHOR_EMAIL={shlex.quote(IDENTITY[1])};; esac
case "$GIT_COMMITTER_EMAIL" in *{NOREPLY}) ;; *) GIT_COMMITTER_NAME={shlex.quote(IDENTITY[0])}; GIT_COMMITTER_EMAIL={shlex.quote(IDENTITY[1])};; esac
export GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL
"""


def rewrite(repo: Path, paths: bool) -> None:
    trees_before = git(repo, "log", "--all", "--format=%T").split()
    args = ["filter-branch", "-f", "--env-filter", ENV_FILTER]
    if paths:
        step = f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --tree-filter-step " \
               f"{shlex.quote(repo.name)} {shlex.quote(repo.parent.name)}"
        args += ["--tree-filter", step]
    git(repo, *args, "--", "--all", env={"FILTER_BRANCH_SQUELCH_WARNING": "1"})
    # The old commits leave the local repo too (the bundle keeps them).
    for ref in git(repo, "for-each-ref", "--format=%(refname)", "refs/original/").split():
        git(repo, "update-ref", "-d", ref)
    git(repo, "reflog", "expire", "--expire=now", "--all")
    git(repo, "gc", "--prune=now", "--quiet")
    if not paths and git(repo, "log", "--all", "--format=%T").split() != trees_before:
        raise RuntimeError("the rewrite changed file contents; restore from the bundle")
    if paths:
        git(repo, "checkout", "--", ".")   # the working tree follows the rewritten HEAD


def github(repo: Path) -> tuple[str | None, str]:
    """(ORG/name, '') when the remote is this repo's in ORG, else (None, reason)."""
    # The configured URL, as written (`remote get-url` would apply url.*.insteadOf rewrites).
    url = git(repo, "config", "--get", "remote.origin.url", check=False).strip()
    if not url:
        return None, "no remote"
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", url)
    if not m or m.group(1) != ORG or m.group(2) != repo.name:
        return None, f"remote {url} is not {ORG}/{repo.name}; refused"
    return f"{ORG}/{repo.name}", ""


def github_check(full: str) -> dict:
    """Before anything is rewritten: GitHub must show the repo private, and the token must be
    allowed to administer it. Returns {"exists", "description"}."""
    view = gh("repo", "view", full, "--json", "visibility,description,viewerPermission")
    if view.returncode != 0:
        return {"exists": False, "description": ""}
    info = json.loads(view.stdout or "{}")
    if info.get("visibility") != "PRIVATE":
        raise RuntimeError(f"GitHub reports {full} as {info.get('visibility')}; refused (only private repos are recreated)")
    if info.get("viewerPermission") not in (None, "ADMIN"):
        raise RuntimeError(f"the GitHub token cannot administer {full} ({info.get('viewerPermission')}); nothing changed")
    return {"exists": True, "description": info.get("description") or ""}


def recreate(repo: Path, full: str, state: dict) -> str:
    if state["exists"]:
        d = gh("repo", "delete", full, "--yes")
        if d.returncode != 0 and gh("repo", "view", full).returncode == 0:
            raise RuntimeError(f"gh repo delete: {(d.stderr or d.stdout).strip()[:300]}")
    # A missing repo (deleted on an earlier, interrupted run) is simply created.
    c = gh("repo", "create", full, "--private", "--description", state["description"][:350])
    if c.returncode != 0:
        raise RuntimeError(f"gh repo create: {(c.stderr or c.stdout).strip()[:300]}")
    git(repo, "push", "--quiet", "origin", "--all")
    git(repo, "push", "--quiet", "origin", "--tags")
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
    git(repo, "branch", "--set-upstream-to", f"origin/{branch}", check=False)
    v = gh("repo", "view", full, "--json", "visibility", "-q", ".visibility").stdout.strip()
    if v != "PRIVATE":
        raise RuntimeError(f"GitHub reports {full} as {v or 'unknown'} after the push")
    return "recreated private"


def fix(repo: Path, paths: bool) -> tuple[str, str]:
    """Returns (status, detail)."""
    if git(repo, "status", "--porcelain").strip():
        return "skipped", "uncommitted changes"
    full, why = github(repo)
    if not full and why != "no remote":
        return "refused", why
    pending = pending_file(repo)
    if pending.exists():
        # Rewritten on an earlier run whose GitHub step failed: only that step is left.
        state = json.loads(pending.read_text())
        bundle = state.get("bundle", "")
    else:
        state = github_check(full) if full else {}
        BACKUP.mkdir(parents=True, exist_ok=True)
        bundle = str(BACKUP / f"{repo.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.bundle")
        git(repo, "bundle", "create", bundle, "--all")
        rewrite(repo, paths)
        left = {k: v for k, v in problems(repo, paths).items() if k != "github_not_yet_recreated"}
        if needs_fix(left):
            return "error", f"still: {left}; backup {bundle}"
        if not full:
            return "rewritten (no remote)", f"backup {bundle}"
        pending.write_text(json.dumps({**state, "bundle": bundle}))
    status = recreate(repo, full, state)
    pending.unlink()
    return status, f"backup {bundle}"


def record(repo: Path, before: dict, status: str, detail: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write("\t".join([datetime.now().isoformat(timespec="seconds"), str(repo), json.dumps(before),
                            status, detail]) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="*", type=Path)
    ap.add_argument("--apply", action="store_true", help="fix them (default: list only)")
    ap.add_argument("--paths", action="store_true", help="also remove run logs and local paths from the history")
    ap.add_argument("--limit", type=int, default=0, help="fix at most this many")
    ap.add_argument("--tree-filter-step", nargs=2, metavar=("REPO", "PAPER"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.tree_filter_step:
        tree_filter_step(*a.tree_filter_step)
        return 0
    roots = a.roots or sorted(PAPERS.glob("rng_europepmc_screen*"))
    todo = [(r, p) for r in find_repos(roots) if needs_fix(p := problems(r, a.paths))]
    print(f"{len(todo)} repo(s) to fix" + ("" if a.apply else " (dry run; --apply to fix)"))
    failed = 0
    for i, (repo, p) in enumerate(todo):
        if a.limit and i >= a.limit:
            break
        print(f"- {repo.parent.name}/{repo.name}: {json.dumps(p)}")
        if not a.apply:
            continue
        try:
            status, detail = fix(repo, a.paths)
        except Exception as e:  # noqa: BLE001 -- one repo's failure is logged; the rest go on
            status, detail = "error", str(e)[:500]
        failed += status in ("error", "refused")
        print(f"    {status}: {detail}")
        record(repo, p, status, detail)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
