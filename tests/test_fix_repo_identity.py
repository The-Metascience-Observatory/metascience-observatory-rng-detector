"""scripts/fix_repo_identity.py against real scratch repos.

GitHub is faked twice over: the repo's https://github.com/<ORG>/<name> remote is redirected to a
local bare repo (git's url.<base>.insteadOf), and `gh` is a small script that logs its calls and
deletes / creates that bare repo. Nothing reaches the network.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ORG = "Metascience-Observatory-Reproductions"
GMAIL = "someone@gmail.com"
NOREPLY = "7319436+delton137@users.noreply.github.com"

FAKE_GH = r'''#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
a = sys.argv[1:]
with open(os.environ["FAKE_GH_LOG"], "a") as fh:
    fh.write(json.dumps(a + (["TOKEN=" + os.environ["GH_TOKEN"]] if os.environ.get("GH_TOKEN") else [])) + "\n")
bare = os.environ["FAKE_GH_BARE"]
if a[:2] == ["repo", "view"]:
    if not os.path.isdir(bare):
        sys.exit(1)
    vis = os.environ.get("FAKE_GH_VISIBILITY", "PRIVATE")
    print(vis if "-q" in a else json.dumps({"visibility": vis, "description": "A title",
                                            "viewerPermission": os.environ.get("FAKE_GH_PERM", "ADMIN")}))
elif a[:2] == ["repo", "delete"]:
    shutil.rmtree(bare)
elif a[:2] == ["repo", "create"]:
    subprocess.run(["git", "init", "-q", "--bare", bare], check=True)
'''


def g(repo, *args, env=None):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          env={**os.environ, **(env or {})}).stdout


def commit(repo, msg, email, name="Dan Elton"):
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", msg,
      env={"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
           "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email})


@pytest.fixture
def world(tmp_path, monkeypatch):
    paper = tmp_path / "papers" / "rng_europepmc_screen" / "10.1--x"
    repo = paper / "J-2024-PMC1-10.1--x-plots"
    (repo / "screen").mkdir(parents=True)
    g(tmp_path, "init", "-q", str(repo))
    abs_csv = f"/home/dan/Dropbox/papers/rng_europepmc_screen/10.1--x/{repo.name}/screen/a.csv"
    (repo / "README.md").write_text("# Repo\n")
    (repo / "replay.R").write_text("set.seed(1); z <- rnorm(30)\n")
    (repo / "screen" / "run_meta.json").write_text(json.dumps({"input": abs_csv}))
    (repo / "screen" / "a.csv.1a2b3c4d.json").write_text(json.dumps({"file": abs_csv,
                                                                      "pdf": "/home/dan/Dropbox/papers/x/10.1--x/p.pdf",
                                                                      "other": "/media/dan/data/elsewhere/t.txt"}))
    commit(repo, "first", NOREPLY)
    (repo / "notes.md").write_text("more\n")
    commit(repo, "second", GMAIL)
    bare = tmp_path / "github" / f"{repo.name}.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    g(repo, "remote", "add", "origin", f"https://github.com/{ORG}/{repo.name}.git")
    g(repo, "config", f"url.{bare.parent}/.insteadOf", f"https://github.com/{ORG}/")
    g(repo, "push", "-q", "-u", "origin", "HEAD")
    fake = tmp_path / "gh"
    fake.write_text(FAKE_GH)
    fake.chmod(0o755)
    monkeypatch.setenv("FIX_REPO_GH", str(fake))
    monkeypatch.setenv("FIX_REPO_BACKUP", str(tmp_path / "backup"))
    monkeypatch.setenv("FAKE_GH_LOG", str(tmp_path / "gh.log"))
    monkeypatch.setenv("FAKE_GH_BARE", str(bare))
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setenv("FIX_REPO_TOKEN_FILE", str(tmp_path / "no-token"))
    spec = importlib.util.spec_from_file_location(
        "fix_repo_identity", Path(__file__).resolve().parents[1] / "scripts" / "fix_repo_identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "LOG", tmp_path / "fixes.tsv")
    calls = lambda: [json.loads(l) for l in (tmp_path / "gh.log").read_text().splitlines()]  # noqa: E731
    return {"repo": repo, "bare": bare, "mod": mod, "root": paper.parent, "calls": calls, "tmp": tmp_path}


def test_dry_run_lists_and_changes_nothing(world, capsys):
    head = g(world["repo"], "rev-parse", "HEAD")
    assert world["mod"].main([str(world["root"])]) == 0
    out = capsys.readouterr().out
    assert "1 repo(s) to fix (dry run" in out and GMAIL in out
    assert g(world["repo"], "rev-parse", "HEAD") == head
    assert not (world["tmp"] / "gh.log").exists()


def test_apply_rewrites_identity_keeps_trees_and_recreates_private(world):
    repo, mod = world["repo"], world["mod"]
    trees = g(repo, "log", "--all", "--format=%T")
    assert mod.main(["--apply", str(world["root"])]) == 0
    assert set(g(repo, "log", "--all", "--format=%ae%n%ce").split()) == {NOREPLY}
    assert g(repo, "log", "-1", "--format=%an").strip() == "delton137"
    assert g(repo, "log", "--all", "--format=%T") == trees, "identity only: file contents unchanged"
    # Deleted and recreated, private, with the description kept; then the new history is on the remote.
    calls = world["calls"]()
    assert [c[:2] for c in calls[:3]] == [["repo", "view"], ["repo", "delete"], ["repo", "create"]]
    assert "--private" in calls[2] and "A title" in calls[2]
    remote = subprocess.run(["git", "--git-dir", str(world["bare"]), "log", "--all", "--format=%ae"],
                            capture_output=True, text=True, check=True).stdout.split()
    assert set(remote) == {NOREPLY}
    assert list((world["tmp"] / "backup").glob("*.bundle")), "a backup bundle"
    assert "recreated private" in (world["tmp"] / "fixes.tsv").read_text()
    assert not g(repo, "for-each-ref", "refs/original/").strip()


def test_paths_removes_run_logs_and_relativizes(world):
    repo, mod = world["repo"], world["mod"]
    assert mod.main(["--apply", "--paths", str(world["root"])]) == 0
    assert not mod.log_files(repo), "run logs gone from every commit"
    assert not mod.path_files(repo), "no local path left in the history"
    sidecar = json.loads(g(repo, "show", "HEAD:screen/a.csv.1a2b3c4d.json"))
    assert sidecar == {"file": "<repo>/screen/a.csv", "pdf": "<paper>/p.pdf", "other": "<local path>"}
    assert g(repo, "show", "HEAD:replay.R") == "set.seed(1); z <- rnorm(30)\n"


def test_a_public_repo_is_refused_and_kept(world, monkeypatch):
    monkeypatch.setenv("FAKE_GH_VISIBILITY", "PUBLIC")
    assert world["mod"].main(["--apply", str(world["root"])]) == 1
    assert ["repo", "delete"] not in [c[:2] for c in world["calls"]()]
    assert world["bare"].exists()


def test_dirty_or_foreign_repos_are_left_alone(world):
    repo, mod = world["repo"], world["mod"]
    (repo / "README.md").write_text("edited\n")
    assert mod.fix(repo, False)[0] == "skipped"
    g(repo, "checkout", "--", "README.md")
    g(repo, "remote", "set-url", "origin", "https://github.com/someone/else.git")
    status, why = mod.fix(repo, False)
    assert status == "refused" and "is not" in why


def test_relativize():
    spec = importlib.util.spec_from_file_location(
        "f", Path(__file__).resolve().parents[1] / "scripts" / "fix_repo_identity.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.relativize('"/home/dan/x/P/R/a.csv" and C:\\Users\\dan\\R\\b', "R", "P") == '"<repo>/a.csv" and <repo>/b'
    assert m.relativize("/home/dan/PR/a", "R", "P") == "<local path>", "a name must be a whole path segment"


def test_the_org_token_file_goes_to_gh_only(world, monkeypatch):
    tok = world["tmp"] / "token"
    tok.write_text("github_pat_TEST\n")
    tok.chmod(0o644)
    monkeypatch.setattr(world["mod"], "TOKEN_FILE", tok)
    head = g(world["repo"], "rev-parse", "HEAD")
    assert world["mod"].main(["--apply", str(world["root"])]) == 1, "a token others can read is refused"
    assert not (world["tmp"] / "gh.log").exists()
    assert g(world["repo"], "rev-parse", "HEAD") == head, "refused before anything was rewritten"
    tok.chmod(0o600)
    assert world["mod"].main(["--apply", str(world["root"])]) == 0
    assert all(c[-1] == "TOKEN=github_pat_TEST" for c in world["calls"]())


def test_no_admin_right_changes_nothing(world, monkeypatch):
    monkeypatch.setenv("FAKE_GH_PERM", "WRITE")
    head = g(world["repo"], "rev-parse", "HEAD")
    assert world["mod"].main(["--apply", str(world["root"])]) == 1
    assert g(world["repo"], "rev-parse", "HEAD") == head


def test_a_failed_github_step_is_finished_by_a_rerun(world, monkeypatch):
    mod = world["mod"]
    real = mod.recreate
    monkeypatch.setattr(mod, "recreate", lambda *a: (_ for _ in ()).throw(RuntimeError("network down")))
    assert mod.main(["--apply", str(world["root"])]) == 1
    assert mod.pending_file(world["repo"]).exists()
    assert mod.problems(world["repo"], False) == {"emails": [], "github_not_yet_recreated": True}
    monkeypatch.setattr(mod, "recreate", real)
    assert mod.main(["--apply", str(world["root"])]) == 0
    assert not mod.pending_file(world["repo"]).exists()
    remote = subprocess.run(["git", "--git-dir", str(world["bare"]), "log", "--all", "--format=%ae"],
                            capture_output=True, text=True, check=True).stdout.split()
    assert set(remote) == {NOREPLY}
