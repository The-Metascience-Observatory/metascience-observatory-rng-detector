"""Triage every new paper folder of a screen project and build its reproduction repo, unattended.

    python scripts/run_repo_agents.py SCREEN_DIR [--parallel 4] [--model sonnet]
        [--ai-name "Claude Sonnet 5.5"] [--follow UNIT ...] [--interval 900] [--once] [--dry-run]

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
   re-triages, and then builds the repo or writes a note. `check_repo.py` (with the replays) must
   pass. A failed paper is retried once, with the gate's output added to the prompt. A second
   failure is left for a person (runs/repo_agents/human_queue.txt).
4. **Push.** Each repo that passes the gate is created in the GitHub org
   Metascience-Observatory-Reproductions as a PRIVATE repo and pushed, by this driver (agents
   can't reach GitHub), and its visibility is checked afterwards. Local repos from earlier runs
   that pass the gate and have no remote are pushed the same way. A name that already exists on
   GitHub is never touched. Log: runs/repo_agents/pushes.tsv. --no-push turns this off.

Both agents run through the `claude` CLI (`--print`) on --model, at nice 10 with one math
thread. The agents' `gh` and `git push` are blocked; only the driver pushes. Per-folder logs go to
runs/repo_agents/logs/, and one row per agent run to runs/repo_rollout.csv.

Billing (--auth): by default the CLI runs on the Anthropic API with the key in
~/.config/ber/anthropic.env (ANTHROPIC_API_KEY=...). If an API run fails on billing or the key
(credit balance too low, spend limit, invalid key), that run is repeated on the logged-in Claude
Code subscription, and so is every later agent run of this driver. --auth subscription skips the API.

--follow: keep passing every --interval seconds while any of these systemd --user units is
active, then do one last pass and exit. Without --follow (or with --once) a single pass is made.
"""

from __future__ import annotations

import argparse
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
API_KEY_FILE = Path.home() / ".config" / "ber" / "anthropic.env"   # ANTHROPIC_API_KEY=...; never logged
BLOCKED = ["Bash(gh:*)", "Bash(git push:*)", "Bash(gh *)", "Bash(git push *)", "WebSearch"]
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


def claude(prompt: str, add_dirs: list[Path], model: str, timeout: int, log_path: Path) -> tuple[int, float]:
    if AUTH["mode"] == "api" and not API_OUT.is_set():
        key = api_key()
        if key:
            start = log_path.stat().st_size if log_path.exists() else 0
            rc, mins = _claude(prompt, add_dirs, model, timeout, log_path, key)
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
    return _claude(prompt, add_dirs, model, timeout, log_path, None)


def _claude(prompt: str, add_dirs: list[Path], model: str, timeout: int, log_path: Path,
            key: str | None) -> tuple[int, float]:
    # Billing: with a key the CLI bills the Anthropic API; without one it uses the logged-in
    # Claude Code subscription. Never inherit a key or token from the driver's own environment.
    e = env()
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        e.pop(k, None)
    if key:
        e["ANTHROPIC_API_KEY"] = key
    cmd = ["nice", "-n", "10", "claude", "--print", "--model", model, "--output-format", "text",
           "--permission-mode", "acceptEdits", "--allowedTools", *TOOLS, "--disallowedTools", *BLOCKED]
    for a in add_dirs:
        cmd += ["--add-dir", str(a)]
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as fh:
        via = " via Anthropic API" if key else " via Claude Code subscription"
        fh.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} model {model}{via}\n")
        fh.flush()
        # One agent at a time across every script that runs them (this driver, fix_recipes.py, ...).
        with open(OUT / "agent.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            t0 = time.time()
            try:
                r = subprocess.run(cmd, input=prompt, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, text=True,
                                   timeout=timeout, env=e)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                fh.write("\n===== TIMEOUT\n")
                rc = 124
    tail = log_path.read_text(errors="replace")[-600:].lower()
    if "hit your" in tail and "limit" in tail:   # Claude usage limit: not the paper's fault
        LIMITED.set()
        rc = 75
    return rc, (time.time() - t0) / 60


LIMITED = threading.Event()
API_OUT = threading.Event()     # the API key failed (credits, spend limit, bad key): subscription from now on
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
    cols = ["time", "stage", "paper", "category", "decision", "minutes", "agent_exit", "checker", "attempt"]
    with LOCK:
        new = not p.exists()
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
    rc, mins = claude(prompt, [a.screen], a.model, TRIAGE_TIMEOUT, OUT / "logs" / f"triage_{names[0]}.log")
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
                 "checker": "PASS" if ok else "FAIL", "attempt": st.tries("triage", d.name)})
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
              .replace("{COMMIT_TRAILER}", f"Co-Authored-By: {a.ai_name} <noreply@anthropic.com>")) + RESOURCES
    last = OUT / "gate" / f"{d.name}.txt"
    if attempt > 1 and last.exists():
        prompt += ("\n\n## Earlier attempt\n\nAn earlier attempt on this folder failed the QA gate. Its output was:\n\n```\n"
                   + last.read_text()[-4000:] + "\n```\nStart from what is in the folder; fix every BAD line.")
    rc, mins = claude(prompt, [d, a.screen], a.model, REPO_TIMEOUT, OUT / "logs" / f"repo_{d.name}.log")
    if rc == 75:
        st.bump("repo", d.name, -1)
        log(f"repo {d.name}: usage limit, not counted")
        return
    if has_repo(d):                   # the README notice, in case the agent left it out or changed it
        subprocess.run([PY, "scripts/add_important.py", str(d), "--commit", "--trailer",
                        f"Co-Authored-By: {a.ai_name} <noreply@anthropic.com>"], cwd=HERE, capture_output=True)
    ok, out = gate(d, run=True)
    last.parent.mkdir(exist_ok=True)
    last.write_text(out)
    cat, dec = triage_info(d)
    rollout({"time": datetime.now().isoformat(timespec="seconds"), "stage": "repo", "paper": d.name, "category": cat,
             "decision": dec, "minutes": round(mins, 1), "agent_exit": rc, "checker": "PASS" if ok else "FAIL",
             "attempt": attempt})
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
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--auth", choices=["api", "subscription"], default="api",
                    help="billing: api (default; the key in ~/.config/ber/anthropic.env, falling back to the "
                         "Claude Code subscription once the API is out of credits) or subscription only")
    ap.add_argument("--ai-name", default="Claude Sonnet 5.5")
    ap.add_argument("--follow", nargs="*", default=[])
    ap.add_argument("--interval", type=int, default=900)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-push", dest="push", action="store_false",
                    help="build repos locally only (default: push each passing repo to GitHub, private)")
    a = ap.parse_args()
    AUTH["mode"] = a.auth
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
            log("Claude usage limit reached; waiting 30 min before the next pass")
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
