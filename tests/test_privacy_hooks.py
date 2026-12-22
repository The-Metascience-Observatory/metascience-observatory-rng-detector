"""Preventive privacy hooks and checkers: scripts/check_commit_emails.py,
scripts/check_machine_names.py, .githooks/, and their checks in scripts/check_repo.py."""

from __future__ import annotations

import gzip
import io
import os
import stat
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
SCRIPTS = HERE / "scripts"
HOOKS = HERE / ".githooks"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_commit_emails as emails  # noqa: E402
import check_machine_names as names  # noqa: E402

LABEL_A = "Mac" + "Book"
LABEL_B = "i" + "Mac"
LABEL_C = "Mac" + "-mini"
LABEL_D = "Mac" + " mini"
LABEL_E = "Mac" + "mini"
LOCAL = ".local"
NOREPLY = "7319436+delton137@users.noreply.github.com"


def host_token() -> str:
    return "Desk-" + LABEL_A + LOCAL


def git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_SYSTEM"] = "/dev/null"
    env["RNGDETECT_PYTHON"] = sys.executable
    if extra:
        env.update(extra)
    return env


def git(root: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
        env=git_env(env),
    )


def init_repo(root: Path, hooks_path: Path | str | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    assert git(root, "init", "-q", "-b", "main").returncode == 0
    for key, val in (
        ("user.name", "delton137"),
        ("user.email", NOREPLY),
        ("commit.gpgsign", "false"),
    ):
        assert git(root, "config", key, val).returncode == 0
    if hooks_path is not None:
        assert git(root, "config", "core.hooksPath", str(hooks_path)).returncode == 0


# ---------------------------------------------------------------------------- check_commit_emails


def test_consumer_and_hostname_emails_blocked():
    blocked = [
        "someone@gmail.com",
        "someone@googlemail.com",
        "someone@hotmail.co.uk",
        "someone@outlook.com",
        "someone@live.co.uk",
        "someone@msn.com",
        "someone@yahoo.co.jp",
        "someone@mail.yahoo.com",
        "someone@icloud.com",
        "someone@me.com",
        "someone@aol.com",
        "someone@proton.me",
        "someone@protonmail.com",
        "Someone@Gmail.COM",
        "someone@desk-" + LABEL_A.lower() + LOCAL,
        "someone@desk-" + LABEL_A.lower(),
        "someone@my-host.lan",
        "someone@my-host.home",
        "someone@my-host.localdomain",
        "someone@my-host.internal",
        "someone@plain" + LOCAL,
        "someone@office-" + LABEL_B.lower() + ".example.com",
        "someone@studio-" + LABEL_C.lower() + ".example.com",
        "noreply@desk-" + LABEL_A.lower() + LOCAL,
    ]
    for addr in blocked:
        assert emails.is_blocked_email(addr), addr

    assert emails.block_reason("someone@desk-" + LABEL_A.lower() + LOCAL) == "hostname-derived"
    assert emails.block_reason("someone@gmail.com") == "consumer-domain"


def test_allowed_emails_pass():
    allowed = [
        NOREPLY,
        "alectionary@users.noreply.github.com",
        "noreply@github.com",
        "noreply@anthropic.com",
        "noreply@gmail.com",
        "noreply+bot@outlook.com",
        "someone@example.com",
        "someone@example.org",
        "someone@notgmail.com",
        "someone@livejournal.com",
        "someone@yahoo-inc.com",
        "someone@imaculate.example.com",
        "someone@files.internal.example.com",
    ]
    for addr in allowed:
        assert not emails.is_blocked_email(addr), addr


def test_commit_message_trailers_and_body_checked():
    msg = textwrap.dedent(
        """\
        Update replay

        Reach someone@gmail.com with questions.

        Co-Authored-By: Sam <someone@yahoo.com>
        Co-Authored-By: Claude <noreply@anthropic.com>
        """
    )
    hits = emails.message_hits(msg)
    assert [(kind, addr) for kind, addr, _ in hits] == [
        ("message", "someone@gmail.com"),
        ("trailer", "someone@yahoo.com"),
    ]


def test_email_ci_skips_published_history(tmp_path: Path):
    repo = tmp_path / "repo"
    init_repo(repo)
    (repo / "a.txt").write_text("one\n")
    assert git(repo, "add", "a.txt").returncode == 0
    assert git(repo, "commit", "-q", "-m", "old", env={"GIT_AUTHOR_EMAIL": "old@icloud.com", "GIT_COMMITTER_EMAIL": "old@icloud.com"}).returncode == 0
    published = git(repo, "rev-parse", "HEAD").stdout.strip()

    (repo / "b.txt").write_text("two\n")
    assert git(repo, "add", "b.txt").returncode == 0
    assert git(repo, "commit", "-q", "-m", "new", env={"GIT_AUTHOR_EMAIL": "new@me.com", "GIT_COMMITTER_EMAIL": "new@me.com"}).returncode == 0
    incoming = git(repo, "rev-parse", "HEAD").stdout.strip()

    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_commit_emails.py"), "ci", "--repo", str(repo)],
        capture_output=True,
        text=True,
        env=git_env({"GITHUB_EVENT_NAME": "pull_request", "PR_BASE": published, "PR_HEAD": incoming, "DEFAULT_BRANCH": "main"}),
    )
    assert r.returncode == 1
    assert "new@me.com" in r.stderr
    assert "old@icloud.com" not in r.stderr


# ---------------------------------------------------------------------------- check_machine_names


def test_machine_hostnames_and_home_paths_detected():
    banner = ("Darwin " + host_token() + " arm64\n").encode()
    hits = names.scan_bytes("solver.log", banner)
    assert len(hits) == 1 and host_token() in hits[0] and ":1:" in hits[0]

    for tok in (LABEL_A, "Office-" + LABEL_B, LABEL_C, LABEL_D, LABEL_E, "my-host" + LOCAL, "user@plain" + LOCAL):
        assert names.scan_bytes("notes.txt", (tok + "\n").encode()), tok

    for path_text in (
        "/Users/" + "jdoe/repo/run.log",
        "cd /home/" + "jdoe/work",
        "C:\\Users\\" + "jdoe\\repo\\a.csv",
    ):
        hits = names.scan_bytes("run.log", (path_text + "\n").encode())
        assert len(hits) == 1 and "home directory" in hits[0], (path_text, hits)


def test_code_identifiers_generic_homes_and_urls_pass():
    samples = [
        "self.local = 1\n",
        "FourColumnClassification.local\n",
        "An update uses remote..local.\n",
        "plain" + LOCAL + "\n",
        "/Users/codex/work/repo\n",
        "/home/ubuntu/project\n",
        "/home/runner/work/repo\n",
        "/Users/<user>/repo\n",
        r"C:\Users\runner\work\a.csv" + "\n",
        "https://example.org/home/article/42\n",
        "see www.example.com/Users/list\n",
    ]
    for sample in samples:
        assert names.scan_bytes("code.py", sample.encode()) == [], sample


def test_gzip_and_zip_members_scanned():
    banner = ("Darwin " + host_token() + " arm64\n").encode()
    gz_hits = names.scan_bytes("run.log.gz", gzip.compress(banner))
    assert any("(gzip)" in h and host_token() in h for h in gz_hits), gz_hits

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("solver.log", banner)
    zip_hits = names.scan_bytes("artifact.zip", buf.getvalue())
    assert any("zip:solver.log" in h for h in zip_hits), zip_hits


def test_checker_scripts_pass_their_own_scan():
    for rel in ("scripts/check_commit_emails.py", "scripts/check_machine_names.py"):
        assert names.scan_bytes(rel, (HERE / rel).read_bytes()) == [], rel


# ---------------------------------------------------------------------------- .githooks/


def test_hooks_are_executable_and_guard_external_repro_repo(tmp_path: Path):
    for hook in ("pre-commit", "commit-msg", "pre-push"):
        mode = os.stat(HOOKS / hook).st_mode
        assert mode & stat.S_IXUSR, f".githooks/{hook} must be executable"

    # Point a separate reproduction repo directly at rngdetect/.githooks (as redo_repos.py does).
    bare = tmp_path / "remote.git"
    assert git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare)).returncode == 0
    repo = tmp_path / "repro"
    init_repo(repo, hooks_path=HOOKS)
    assert git(repo, "remote", "add", "origin", str(bare)).returncode == 0

    # 1. pre-commit blocks a staged machine hostname and a personal home path.
    (repo / "notes.md").write_text("Built on " + host_token() + "\n")
    assert git(repo, "add", "notes.md").returncode == 0
    blocked_host = git(repo, "commit", "-m", "add notes")
    assert blocked_host.returncode != 0
    assert host_token() in blocked_host.stderr

    (repo / "notes.md").write_text("See /Users/" + "jdoe/work/data.csv\n")
    assert git(repo, "add", "notes.md").returncode == 0
    blocked_home = git(repo, "commit", "-m", "add notes")
    assert blocked_home.returncode != 0
    assert "home directory" in blocked_home.stderr

    # 2. commit-msg blocks consumer-domain author email and trailer email.
    (repo / "notes.md").write_text("Clean notes.\n")
    assert git(repo, "add", "notes.md").returncode == 0
    blocked_email = git(
        repo,
        "commit",
        "-m",
        "clean",
        env={"GIT_AUTHOR_EMAIL": "someone@gmail.com", "GIT_COMMITTER_EMAIL": NOREPLY},
    )
    assert blocked_email.returncode != 0
    assert "someone@gmail.com" in blocked_email.stderr

    blocked_trailer = git(repo, "commit", "-m", "clean\n\nCo-Authored-By: Sam <someone@yahoo.com>")
    assert blocked_trailer.returncode != 0
    assert "someone@yahoo.com" in blocked_trailer.stderr

    # 3. Clean commit succeeds and pushes cleanly.
    ok = git(repo, "commit", "-m", "Initial commit\n\nCo-Authored-By: Claude <noreply@anthropic.com>")
    assert ok.returncode == 0, ok.stderr
    pushed = git(repo, "push", "-u", "origin", "main")
    assert pushed.returncode == 0, pushed.stderr

    # 4. pre-push catches a bad commit that bypassed commit-msg with --no-verify.
    (repo / "more.md").write_text("more\n")
    assert git(repo, "add", "more.md").returncode == 0
    bypassed = git(
        repo,
        "commit",
        "--no-verify",
        "-m",
        "bypassed",
        env={"GIT_AUTHOR_EMAIL": "someone@proton.me", "GIT_COMMITTER_EMAIL": NOREPLY},
    )
    assert bypassed.returncode == 0, bypassed.stderr
    denied = git(repo, "push", "origin", "main")
    assert denied.returncode != 0
    assert "someone@proton.me" in denied.stderr


def test_pre_push_skips_already_published_history_on_new_branch(tmp_path: Path):
    bare = tmp_path / "remote.git"
    assert git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare)).returncode == 0
    repo = tmp_path / "repo"
    init_repo(repo, hooks_path=HOOKS)
    assert git(repo, "remote", "add", "origin", str(bare)).returncode == 0

    (repo / "old.txt").write_text("old\n")
    assert git(repo, "add", "old.txt").returncode == 0
    assert git(
        repo,
        "commit",
        "--no-verify",
        "-m",
        "already published",
        env={"GIT_AUTHOR_EMAIL": "old@gmail.com", "GIT_COMMITTER_EMAIL": "old@gmail.com"},
    ).returncode == 0
    assert git(repo, "push", "--no-verify", "-u", "origin", "main").returncode == 0

    assert git(repo, "checkout", "-q", "-b", "feature").returncode == 0
    (repo / "new.txt").write_text("clean\n")
    assert git(repo, "add", "new.txt").returncode == 0
    assert git(repo, "commit", "-m", "new work").returncode == 0
    pushed = git(repo, "push", "-u", "origin", "feature")
    assert pushed.returncode == 0, pushed.stderr
    assert "checked 1 commit" in pushed.stdout


# ---------------------------------------------------------------------------- check_repo.py


def test_check_repo_flags_machine_hostname_and_trailer_email(tmp_path: Path):
    paper = tmp_path / "10.1--x"
    paper.mkdir()
    (paper / "rng_triage.md").write_text("# Triage: x\n\nVerdict: finding\nDecision: repo\n")
    repo = paper / "J-2024-PMC1-10.1--x-plots"
    init_repo(repo)
    (repo / ".gitignore").write_text("sources/\n")
    (repo / "README.md").write_text("# Reproducing data in \"X\" with a random number generator\n")
    (repo / "replay.py").write_text("print('ok')\n")
    (repo / "compare.csv").write_text("published,generated,diff\n1,1,0\n")
    (repo / "requirements.txt").write_text("numpy\n")
    (repo / "notes.txt").write_text("Generated on " + host_token() + "\n")
    assert git(repo, "add", "-A").returncode == 0
    assert git(repo, "commit", "-q", "-m", "Add repo\n\nCo-Authored-By: Sam <someone@gmail.com>").returncode == 0

    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_repo.py"), str(paper), "--no-run"],
        capture_output=True,
        text=True,
        env=git_env(),
    ).stdout
    assert "BAD  no consumer-domain or hostname-derived emails in commit messages or trailers" in out, out
    assert "someone@gmail.com" not in out, "check_repo.py should not echo leaked personal emails"
    assert "BAD  no machine hostnames in tracked files: notes.txt" in out, out

    # Clean commit passes both checks.
    (repo / "notes.txt").write_text("Clean notes.\n")
    assert git(repo, "add", "notes.txt").returncode == 0
    assert git(repo, "commit", "--amend", "-q", "-m", "Add repo\n\nCo-Authored-By: Claude <noreply@anthropic.com>").returncode == 0
    out_clean = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_repo.py"), str(paper), "--no-run"],
        capture_output=True,
        text=True,
        env=git_env(),
    ).stdout
    assert "ok   no consumer-domain or hostname-derived emails in commit messages or trailers" in out_clean, out_clean
    assert "ok   no machine hostnames in tracked files" in out_clean, out_clean
