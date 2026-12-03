"""Triage every new paper folder of a screen project and build its reproduction repo, unattended.

    python scripts/run_repo_agents.py SCREEN_DIR [--backend claude|agy] [--parallel 4] [--model M]
        [--ai-name NAME] [--follow UNIT ...] [--interval 900] [--once] [--dry-run]

Every pass:
1. **Triage.** Folders with `forensic_review_rng/findings.v2.json` but no `rng_triage.md`, whose
   findings are at least SETTLE_MIN minutes old (so an export still writing is left alone), get
   `scripts/triage_extract.py`. Then a headless Claude CLI agent runs `prompts/triage_agent.md`
   on them, TRIAGE_BATCH folders per agent. The note is checked with `check_repo.py --no-run`.
2. **Likely innocent.** A folder triaged `Category: A` (disclosed or evident generator use) is
   moved to `SCREEN_DIR/likely_innocent/<folder>`. The exporter finds grouped folders
   (workbench.find_paper_dir). Every move is appended to runs/repo_agents/moves.tsv. A folder whose
   note says `Screen artefact: yes` (the matched values are not data, e.g. plot jitter) goes to
   `SCREEN_DIR/screen_artefacts/<folder>` instead, whatever its category, and never gets a repo.
3. **Repos.** Folders triaged B or C whose decision is `pending` and that have no repo get a
   headless agent running `prompts/reproduction_repo_agent.md` with PUSH = no. The agent
   re-triages, and then builds the repo or writes a note. For points plotted in a PDF figure it
   also draws an overlay image per figure (which points are reproduced) and shows them in the
   README. `check_repo.py` (with the replays) must pass. A failed paper is retried once, with the gate's output added to the prompt. A second
   failure is left for a person (runs/repo_agents/human_queue.txt).
4. **Push.** Each repo that passes the gate is created in the GitHub org
   Metascience-Observatory-Reproductions as a PRIVATE repo and pushed, by this driver (agents
   can't reach GitHub), and its visibility is checked afterwards. Local repos from earlier runs
   that pass the gate and have no remote are pushed the same way. A name that already exists on
   GitHub is never touched. Log: runs/repo_agents/pushes.tsv. --no-push turns this off.

Both agents run headless on --backend: the `claude` CLI (default; --model sonnet) or Google
Antigravity's `agy` (--model gemini-3.8-flash-high; `agy models` lists the rest), at nice 10 with
one math thread. The agents' `gh` and `git push` are blocked (claude: --disallowedTools; agy: deny
rules in --settings, and `gh`/`git` wrappers first on PATH that refuse them); only the driver pushes.
agy runs with --sandbox and no file access outside the workspace (the repo, the paper folder and
the screen dir); AGY_ALLOW pre-approves common commands but does not confine. Per-folder logs go to
runs/repo_agents/logs/, and one row per agent run to runs/repo_rollout.csv.

Billing (claude backend, --auth): by default the CLI runs on the Anthropic API with the key in
~/.config/ber/anthropic.env (ANTHROPIC_API_KEY=...). If an API run fails on billing or the key
(credit balance too low, spend limit, invalid key), that run is repeated on the logged-in Claude
Code subscription, and so is every later agent run of this driver. --auth subscription skips the API.

Concurrency: --parallel sets how many triage batches, then repos, a pass runs at once. API-billed
agents run up to API_SLOTS (5) at a time across all scripts; subscription runs stay one at a time.

--follow: keep passing every --interval seconds while any of these systemd --user units is
active, then do one last pass and exit. Without --follow (or with --once) a single pass is made.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PY = "/home/dan/anaconda3/bin/python"
GIT_EMAIL = "7319436+delton137@users.noreply.github.com"   # GitHub user delton137
OUT = HERE / "runs" / "repo_agents"
SETTLE_MIN = 15
TRIAGE_BATCH = 5
TRIAGE_TIMEOUT = 30 * 60
REPO_TIMEOUT = 60 * 60
GROUP = "likely_innocent"
ARTEFACT_GROUP = "screen_artefacts"   # triage says the matched values are not data (e.g. plot jitter)
ORG = "Metascience-Observatory-Reproductions"
TOOLS = ["Read", "Write", "Edit", "Glob", "Grep", "Bash"]
BLOCKED = ["Bash(gh:*)", "Bash(git push:*)", "Bash(gh *)", "Bash(git push *)", "WebSearch"]
API_KEY_FILE = Path.home() / ".config" / "ber" / "anthropic.env"   # ANTHROPIC_API_KEY=...; never logged
BACKENDS = {"claude": ("sonnet", "Claude Sonnet 5.5"),
            "agy": ("gemini-3.8-flash-high", "Gemini 3.8 Flash, Google Antigravity")}
# agy -p has no tool allowlist flag; these go in --settings. In the smoke test a command not on the list
# (`ps aux`) still ran, so the list pre-approves, it does not confine; the sandbox and the PATH wrappers
# are the real limits. Deny rules are meant to win over allow rules (not yet seen in a run).
AGY_ALLOW = [f"command({c})" for c in (
    "python", "python3", "/home/dan/anaconda3/bin/python", "rngdetect", "Rscript", "R", "octave",
    "git", "ls", "cat", "head", "tail", "grep", "find", "sed", "awk", "wc", "sort", "uniq", "diff", "cut",
    "tr", "mkdir", "cp", "mv", "rm", "touch", "echo", "printf", "pwd", "cd", "file", "stat", "du",
    "md5sum", "sha256sum", "xxd", "od", "unzip", "tar", "gzip", "pdftotext", "jq", "test", "true",
    "which", "env", "timeout", "nice", "nproc", "date")]
AGY_DENY = ["command(gh)", "command(git push)", "command(git remote add)", "command(curl)", "command(wget)"]
LOCK = threading.Lock()
RESOURCES = """

## Shared machine

Large corpus screens are running on this machine's GPU and most of its memory. Don't use the GPU:
run any `rngdetect screen` without `--gpu` (the CPU is its default), on one file at a time, with at most
`--jobs 1`. Don't start `rngdetect europepmc`, `pmc-sheets` or `fileset`. Don't build indexes.
GitHub is not available to you (`gh` and `git push` are blocked); that is expected."""


def log(msg: str) -> None:
    with LOCK:
        print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def prompt_body(name: str) -> str:
    """The agent prompt: the text after the instructions-for-the-operator header (first `---`)."""
    t = (HERE / "prompts" / name).read_text()
    return t.split("\n---\n", 1)[1].strip() if "\n---\n" in t else t


def folders(screen: Path) -> list[Path]:
    top = [d for d in screen.iterdir() if d.is_dir() and not d.is_symlink() and (d / "metadata.json").exists()]
    grouped = [d for g in screen.iterdir() if g.is_dir() and not g.is_symlink() and not (g / "metadata.json").exists()
               for d in g.iterdir() if d.is_dir() and not d.is_symlink() and (d / "metadata.json").exists()]
    return sorted(top + grouped, key=lambda d: d.name)


def triage_info(d: Path) -> tuple[str | None, str | None]:
    p = d / "rng_triage.md"
    if not p.exists():
        return None, None
    t = p.read_text(errors="replace")
    c = re.search(r"^\**Category\**:?\**\s*([ABC])\b", t, re.M)
    s = re.search(r"^\**Decision\**:?\**\s*(repo|note only|not reproducible|pending)", t, re.M | re.I)
    return (c.group(1) if c else None), (s.group(1).lower() if s else None)


def is_artefact(d: Path) -> bool:
    """The triage note's `Screen artefact: yes ...` line (plot jitter, IDs, row numbers ...)."""
    p = d / "rng_triage.md"
    return p.exists() and bool(re.search(r"^[-*\s]*\**Screen artefact:?\**:?\s*yes", p.read_text(errors="replace"),
                                         re.M | re.I))


def has_repo(d: Path) -> bool:
    return any(d.glob("*/.git"))


def settled(d: Path) -> bool:
    f = d / "forensic_review_rng" / "findings.v2.json"
    return f.exists() and time.time() - f.stat().st_mtime > SETTLE_MIN * 60


def gate(d: Path, run: bool) -> tuple[bool, str]:
    r = subprocess.run([PY, "scripts/check_repo.py", str(d)] + ([] if run else ["--no-run"]), cwd=HERE,
                       capture_output=True, text=True, timeout=1800, env=env())
    out = (r.stdout + r.stderr)[-6000:]
    return ("RESULT: PASS" in out and r.returncode == 0), out


def env() -> dict:
    e = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1")
    # Commits carry Dan's GitHub username address only, never a personal email (env beats `git -c`).
    for who in ("AUTHOR", "COMMITTER"):
        e[f"GIT_{who}_NAME"], e[f"GIT_{who}_EMAIL"] = "delton137", GIT_EMAIL
    return e


GIT_SHIM = r"""#!/bin/sh
# The git subcommand is the first word after git's own options (-C DIR, -c KEY=VAL, --flags).
skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  case "$a" in
    -C|-c|--git-dir|--work-tree|--namespace) skip=1 ;;
    -*) ;;
    push|send-pack|remote) echo "git $a is blocked for agents; the driver pushes" >&2; exit 1 ;;
    *) break ;;
  esac
done
exec REAL_GIT "$@"
"""


def shims() -> Path:
    """`gh` and `git` wrappers put first on an agy agent's PATH: `gh` and `git push` are refused, other
    git commands go to the real git. Backs up agy's deny rules, which `bash -c` or a script could slip."""
    d = OUT / "agy_shims"
    d.mkdir(parents=True, exist_ok=True)
    real_git = shutil.which("git", path=os.environ["PATH"].replace(str(d), ""))
    (d / "gh").write_text("#!/bin/sh\necho 'gh is blocked for agents; the driver pushes' >&2\nexit 1\n")
    (d / "git").write_text(GIT_SHIM.replace("REAL_GIT", real_git))
    for f in ("gh", "git"):
        (d / f).chmod(0o755)
    return d


def trailer(backend: str, ai_name: str) -> str:
    """The last line of an agent's commits (the prompt's {COMMIT_TRAILER})."""
    return (f"Co-Authored-By: {ai_name} <noreply@anthropic.com>" if backend == "claude"
            else f"Prepared with AI assistance: {ai_name}")


def limit_hit(tail: str, backend: str) -> bool:
    """The agent stopped on a usage limit or quota (not the paper's fault)."""
    tail = tail.lower()
    if backend == "claude":
        return "hit your" in tail and "limit" in tail
    return any(s in tail for s in ("resource_exhausted", "quota", "rate limit", "status 429", "code 429",
                                   "usage limit"))


def api_key() -> str | None:
    """ANTHROPIC_API_KEY from API_KEY_FILE (a `KEY=value` env file), else from the environment."""
    try:
        for line in API_KEY_FILE.read_text().splitlines():
            k, _, v = line.strip().removeprefix("export ").partition("=")
            if k.strip() == "ANTHROPIC_API_KEY" and v.strip().strip("'\""):
                return v.strip().strip("'\"")
    except OSError:
        pass
    return os.environ.get("ANTHROPIC_API_KEY") or None


def api_unusable(tail: str) -> bool:
    """The API run failed on billing or the key itself (out of credits, spend limit, bad key), not on
    the paper: the same run can go to the Claude Code subscription instead."""
    tail = tail.lower()
    return any(s in tail for s in ("credit balance is too low", "reached your specified api usage limits",
                                   "invalid api key", "invalid x-api-key", "authentication_error"))


def agent(prompt: str, add_dirs: list[Path], model: str, timeout: int, log_path: Path,
          backend: str = "claude") -> tuple[int, float]:
    if backend == "claude" and AUTH["mode"] == "api" and not API_OUT.is_set():
        key = api_key()
        if key:
            start = log_path.stat().st_size if log_path.exists() else 0
            rc, mins = _agent(prompt, add_dirs, model, timeout, log_path, backend, key)
            with open(log_path, errors="replace") as fh:
                fh.seek(start)
                tail = fh.read()[-1500:]
            if rc == 0 or not api_unusable(tail):
                return rc, mins
            API_OUT.set()
            log("Anthropic API unusable (out of credits, spend limit or bad key): "
                "this and later agents run on the Claude Code subscription")
        else:
            API_OUT.set()
            log(f"no ANTHROPIC_API_KEY in {API_KEY_FILE}: agents run on the Claude Code subscription")
    return _agent(prompt, add_dirs, model, timeout, log_path, backend, None)


def _agent(prompt: str, add_dirs: list[Path], model: str, timeout: int, log_path: Path,
           backend: str, key: str | None) -> tuple[int, float]:
    e = env()
    # Billing: with a key the CLI bills the Anthropic API; without one it uses the logged-in
    # Claude Code subscription. Never inherit a key or token from the driver's own environment.
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        e.pop(k, None)
    if key:
        e["ANTHROPIC_API_KEY"] = key
    if backend == "claude":
        cmd = ["nice", "-n", "10", "claude", "--print", "--model", model, "--output-format", "text",
               "--permission-mode", "acceptEdits", "--allowedTools", *TOOLS, "--disallowedTools", *BLOCKED]
        for a in add_dirs:
            cmd += ["--add-dir", str(a)]
        stdin = prompt
    elif backend == "agy":
        # Keep file access to the workspace (cwd + --add-dir) and run commands in agy's terminal sandbox:
        # the 2026-11-19 smoke test ran `ps aux` (not on AGY_ALLOW) and read ~/.claude/ session files.
        settings = {"permissions": {"allow": AGY_ALLOW, "deny": AGY_DENY}, "allowNonWorkspaceAccess": False}
        cmd = ["nice", "-n", "10", "agy", "--model", model, "--output-format", "text", "--mode", "accept-edits",
               "--disable-slash-commands", "--sandbox", "--settings", json.dumps(settings)]
        for a in add_dirs:
            cmd += ["--add-dir", str(a)]
        # agy takes the prompt as --print's value only (it does not read stdin in text mode); one argv
        # string is capped at 128 KiB on Linux, so a long prompt goes through a file.
        if len(prompt.encode()) < 100_000:
            cmd.append(f"--print={prompt}")
        else:
            pf = log_path.with_suffix(".prompt.md")
            pf.write_text(prompt)
            cmd.append(f"--print=Read the file {pf} in full and carry out its instructions exactly.")
        stdin = None
        e["PATH"] = f"{shims()}:{e['PATH']}"
    else:
        raise ValueError(f"unknown backend {backend}")
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as fh:
        via = "" if backend != "claude" else (" via Anthropic API" if key else " via Claude Code subscription")
        fh.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} {backend} model {model}{via}\n")
        fh.flush()
        # Shared across every script that runs agents (this driver, fix_recipes.py, ...): API-billed
        # claude runs take one of API_SLOTS slots, every other run the single subscription lock.
        with agent_slot(backend == "claude" and key is not None):
            t0 = time.time()
            try:
                r = subprocess.run(cmd, input=stdin, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, text=True,
                                   timeout=timeout, env=e,
                                   stdin=None if stdin is not None else subprocess.DEVNULL)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                fh.write("\n===== TIMEOUT\n")
                rc = 124
    if limit_hit(log_path.read_text(errors="replace")[-600:], backend):
        LIMITED.set()
        rc = 75
    return rc, (time.time() - t0) / 60


claude = agent   # scripts/fix_recipes.py calls it by this name


LIMITED = threading.Event()
API_OUT = threading.Event()     # the API key failed (credits, spend limit, bad key): subscription from now on
ONE_AT_A_TIME = True            # scripts/backfill_overlays.py --parallel N turns the shared lock off
API_SLOTS = 5                   # Dan, 2026-11-20: up to 5 API-billed agents at once (subscription runs: one)


@contextlib.contextmanager
def agent_slot(api: bool):
    """Hold an agent slot while the agent runs. Subscription (and agy) runs share the one `agent.lock`,
    so they stay one at a time (usage limits). API-billed runs take any free `agent_api_<i>.lock` of
    API_SLOTS, so at most API_SLOTS run at once across all processes. Locks are flock()s: a killed
    process releases its slot."""
    if not ONE_AT_A_TIME:
        yield
        return
    if not api:
        with open(OUT / "agent.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            yield
        return
    while True:
        for i in range(API_SLOTS):
            lk = open(OUT / f"agent_api_{i}.lock", "w")
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lk.close()
                continue
            try:
                yield
            finally:
                lk.close()
            return
        time.sleep(5)
AUTH = {"mode": "api"}          # --auth; module-level so fix_recipes.py's calls get the same default


class State:
    def __init__(self, path: Path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {}

    def tries(self, stage: str, name: str) -> int:
        return self.d.get(stage, {}).get(name, 0)

    def bump(self, stage: str, name: str, by: int = 1) -> None:
        with LOCK:
            self.d.setdefault(stage, {})[name] = max(0, self.tries(stage, name) + by)
            tmp = self.path.with_suffix(".part")
            tmp.write_text(json.dumps(self.d, indent=1))
            os.replace(tmp, self.path)


def rollout(row: dict) -> None:
    p = HERE / "runs" / "repo_rollout.csv"
    cols = ["time", "stage", "paper", "category", "decision", "minutes", "agent_exit", "checker", "attempt",
            "backend"]
    with LOCK:
        new = not p.exists()
        if not new:                       # a file from before the backend column: rows before it were claude
            with open(p, newline="") as fh:
                old = list(csv.DictReader(fh))
                head = old and list(old[0].keys())
            if head and "backend" not in head:
                with open(p, "w", newline="") as fh:
                    w = csv.DictWriter(fh, cols)
                    w.writeheader()
                    w.writerows({**{k: r.get(k, "") for k in cols}, "backend": "claude"} for r in old)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in cols})


def move_innocent(screen: Path, d: Path, group: str = GROUP) -> Path:
    if d.parent != screen:              # already grouped
        return d
    dest = screen / group / d.name
    if dest.exists():
        log(f"move skipped, {dest} exists: {d.name}")
        return d
    dest.parent.mkdir(exist_ok=True)
    shutil.move(str(d), str(dest))
    with LOCK, open(OUT / "moves.tsv", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{d}\t{dest}\n")
    log(f"moved to {group}/: {d.name}")
    return dest


def push(d: Path) -> str:
    """Create the paper's repo on GitHub as PRIVATE in ORG and push it. Run by the driver, never by
    an agent, and only after the gate passed. An existing GitHub repo of the same name is never
    touched (left for a person)."""
    repos = [g.parent for g in d.glob("*/.git")]
    if len(repos) != 1:
        return "no_repo"
    r = repos[0]
    if subprocess.run(["git", "-C", str(r), "remote", "get-url", "origin"], capture_output=True).returncode == 0:
        return "has_remote"
    full = f"{ORG}/{r.name}"
    if subprocess.run(["gh", "repo", "view", full], capture_output=True).returncode == 0:
        with LOCK, open(OUT / "human_queue.txt", "a") as fh:
            fh.write(f"{d}\tGitHub repo {full} already exists; not pushed\n")
        return "exists_on_github"
    title = next((l for l in (r / "README.md").read_text(errors="replace").splitlines() if l.startswith("# ")), "# ")[2:]
    c = subprocess.run(["gh", "repo", "create", full, "--private", "--description", title[:350], "--source", str(r),
                        "--remote", "origin", "--push"], capture_output=True, text=True, timeout=600)
    if c.returncode != 0:
        return "error " + (c.stderr or c.stdout).strip().replace("\n", " ")[:150]
    v = subprocess.run(["gh", "repo", "view", full, "--json", "visibility", "-q", ".visibility"],
                       capture_output=True, text=True).stdout.strip()
    status = "pushed" if v == "PRIVATE" else f"VISIBILITY {v}"
    with LOCK, open(OUT / "pushes.tsv", "a") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{d.name}\thttps://github.com/{full}\t{status}\n")
    log(f"push {d.name}: {status} https://github.com/{full}")
    return status


def autodraft(screen: Path, d: Path) -> None:
    """A paper the triage leaves at the top level (B or C, not an artefact):
    draft the journal email with Sonnet, in the background, through the
    toolkit's `draft_batch` (the review page's "Draft email" job; nothing is
    sent). `--new-only`: a paper is drafted once. RNG_AUTODRAFT=0 turns it
    off (Dan, 2026-11-20)."""
    if os.environ.get("RNG_AUTODRAFT", "1") == "0":
        return
    logf = OUT / "logs" / f"autodraft_{d.name}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, "a") as fh:
        subprocess.Popen([PY, "-m", "forensic_metascience_ai_toolkit.draft_batch", str(screen), "--only", d.name,
                          "--new-only", "--model", "sonnet", "--workers", "1"],
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"autodraft {d.name}: email draft started (Sonnet), log {logf.name}")


def run_triage(batch: list[Path], a, st: State) -> None:
    if LIMITED.is_set():
        return
    names = [d.name for d in batch]
    lst = OUT / f"only_{os.getpid()}_{names[0]}.txt"
    lst.write_text("\n".join(names) + "\n")
    subprocess.run([PY, "scripts/triage_extract.py", str(a.screen), "--only", str(lst)], cwd=HERE,
                   capture_output=True, text=True, env=env())
    lst.unlink(missing_ok=True)
    prompt = (prompt_body("triage_agent.md").replace("{FOLDERS}", "\n".join(str(d) for d in batch))
              .replace("{AI_NAME}", a.ai_name)) + RESOURCES
    for d in batch:
        st.bump("triage", d.name)
    rc, mins = agent(prompt, [a.screen], a.model, TRIAGE_TIMEOUT, OUT / "logs" / f"triage_{names[0]}.log",
                     a.backend)
    if rc == 75:
        for d in batch:
            st.bump("triage", d.name, -1)
        log(f"triage batch {names[0]}: usage limit, not counted")
        return
    for d in batch:
        cat, dec = triage_info(d)
        ok, _ = gate(d, run=False) if cat else (False, "")
        rollout({"time": datetime.now().isoformat(timespec="seconds"), "stage": "triage", "paper": d.name,
                 "category": cat, "decision": dec, "minutes": round(mins / len(batch), 1), "agent_exit": rc,
                 "checker": "PASS" if ok else "FAIL", "attempt": st.tries("triage", d.name),
                 "backend": a.backend})
        log(f"triage {d.name}: {cat}/{dec} gate {'PASS' if ok else 'FAIL'}")
        if ok and is_artefact(d):
            move_innocent(a.screen, d, ARTEFACT_GROUP)
        elif cat == "A" and ok:
            move_innocent(a.screen, d)
        elif ok and cat in ("B", "C"):
            autodraft(a.screen, d)


def run_repo(d: Path, a, st: State) -> None:
    if LIMITED.is_set():
        return
    st.bump("repo", d.name)
    attempt = st.tries("repo", d.name)
    prior = (d / "rng_triage.md").read_text(errors="replace")[:2500] if (d / "rng_triage.md").exists() else "none"
    prompt = (prompt_body("reproduction_repo_agent.md").replace("{PAPER_FOLDER}", str(d)).replace("{PUSH}", "no")
              .replace("{PRIOR_TRIAGE}", "\n\n" + prior + "\n")
              .replace("{AI_NAME}", a.ai_name)
              .replace("{COMMIT_TRAILER}", trailer(a.backend, a.ai_name))) + RESOURCES
    last = OUT / "gate" / f"{d.name}.txt"
    if attempt > 1 and last.exists():
        prompt += ("\n\n## Earlier attempt\n\nAn earlier attempt on this folder failed the QA gate. Its output was:\n\n```\n"
                   + last.read_text()[-4000:] + "\n```\nStart from what is in the folder; fix every BAD line.")
    rc, mins = agent(prompt, [d, a.screen], a.model, REPO_TIMEOUT, OUT / "logs" / f"repo_{d.name}.log", a.backend)
    if rc == 75:
        st.bump("repo", d.name, -1)
        log(f"repo {d.name}: usage limit, not counted")
        return
    if has_repo(d):                   # the README notice, in case the agent left it out or changed it
        subprocess.run([PY, "scripts/add_important.py", str(d), "--commit", "--trailer",
                        trailer(a.backend, a.ai_name)], cwd=HERE, capture_output=True)
    ok, out = gate(d, run=True)
    last.parent.mkdir(exist_ok=True)
    last.write_text(out)
    cat, dec = triage_info(d)
    rollout({"time": datetime.now().isoformat(timespec="seconds"), "stage": "repo", "paper": d.name, "category": cat,
             "decision": dec, "minutes": round(mins, 1), "agent_exit": rc, "checker": "PASS" if ok else "FAIL",
             "attempt": attempt, "backend": a.backend})
    log(f"repo {d.name}: {cat}/{dec} repo={has_repo(d)} gate {'PASS' if ok else 'FAIL'} ({mins:.0f} min)")
    if ok and cat == "A":
        move_innocent(a.screen, d)
    if ok and has_repo(d) and a.push:
        push(d)
    if not ok and attempt >= 2:
        with LOCK, open(OUT / "human_queue.txt", "a") as fh:
            fh.write(f"{d}\tgate failed twice\n")


def one_pass(a, st: State) -> int:
    all_f = folders(a.screen)
    tri = [d for d in all_f if (d / "forensic_review_rng" / "findings.v2.json").exists()
           and not (d / "rng_triage.md").exists() and settled(d) and st.tries("triage", d.name) < 2]
    rep = []
    for d in all_f:
        cat, dec = triage_info(d)
        if (cat in ("B", "C") and dec == "pending" and not has_repo(d) and not is_artefact(d)
                and st.tries("repo", d.name) < 2):
            rep.append(d)
    log(f"pass: {len(all_f)} folders; {len(tri)} to triage, {len(rep)} repos to build")
    if a.dry_run:
        for d in tri:
            print("  triage", d)
        for d in rep:
            print("  repo  ", d)
        return 0
    batches = [tri[i:i + TRIAGE_BATCH] for i in range(0, len(tri), TRIAGE_BATCH)]
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda b: run_triage(b, a, st), batches))
    # folders triaged just now that need a repo
    for d in folders(a.screen):
        cat, dec = triage_info(d)
        if (cat in ("B", "C") and dec == "pending" and not has_repo(d) and not is_artefact(d)
                and st.tries("repo", d.name) < 2 and d.name not in {r.name for r in rep}):
            rep.append(d)
    with ThreadPoolExecutor(a.parallel) as ex:
        list(ex.map(lambda d: run_repo(d, a, st), rep))
    if a.push:                        # repos built earlier (or by hand) that pass the gate but were never pushed
        for d in folders(a.screen):
            if has_repo(d) and push_needed(d) and st.tries("push", d.name) < 1:
                st.bump("push", d.name)
                ok, out = gate(d, run=True)
                if ok:
                    push(d)
                else:
                    log(f"not pushed, gate fails: {d.name}")
    return len(tri) + len(rep)


def push_needed(d: Path) -> bool:
    repos = [g.parent for g in d.glob("*/.git")]
    return len(repos) == 1 and subprocess.run(["git", "-C", str(repos[0]), "remote", "get-url", "origin"],
                                              capture_output=True).returncode != 0


def active(units: list[str]) -> bool:
    return any(subprocess.run(["systemctl", "--user", "is-active", "-q", u]).returncode == 0 for u in units)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("screen", type=Path)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="claude",
                    help="agent CLI: claude (Claude Code) or agy (Google Antigravity)")
    ap.add_argument("--model", help="default: sonnet (claude), gemini-3.8-flash-high (agy)")
    ap.add_argument("--auth", choices=["api", "subscription"], default="api",
                    help="claude backend billing: api (default; the key in ~/.config/ber/anthropic.env, "
                         "falling back to the Claude Code subscription once the API is out of credits) "
                         "or subscription (the logged-in Claude Code account only)")
    ap.add_argument("--ai-name", help="name in notes and commit trailers; default per backend")
    ap.add_argument("--follow", nargs="*", default=[])
    ap.add_argument("--interval", type=int, default=900)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-push", dest="push", action="store_false",
                    help="build repos locally only (default: push each passing repo to GitHub, private)")
    a = ap.parse_args()
    AUTH["mode"] = a.auth
    a.model = a.model or BACKENDS[a.backend][0]
    a.ai_name = a.ai_name or BACKENDS[a.backend][1]
    if not shutil.which(a.backend):
        sys.exit(f"{a.backend} CLI not found on PATH")
    a.screen = a.screen.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    lockf = open(OUT / "driver.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run_repo_agents.py is running")
    st = State(OUT / "state.json")
    while True:
        following = bool(a.follow) and not a.once and active(a.follow)
        n = one_pass(a, st)
        if LIMITED.is_set():
            log(f"{a.backend} usage limit reached; waiting 30 min before the next pass")
            time.sleep(1800)
            LIMITED.clear()
            continue
        if a.once or a.dry_run or (not following and n == 0) or not a.follow:
            break
        if not following:
            continue                     # the followed units are done: drain what is left
        time.sleep(a.interval)
    log("done")


if __name__ == "__main__":
    main()
