"""Triage data-reuse paper folders (scripts/reuse_build.py) with one headless agent each.

usage: python scripts/run_reuse_agents.py PROJECT [--only SLUG ...] [--parallel 5] [--model sonnet]
                                          [--redo] [--timeout-min 25]

Each folder without `reuse_triage.md` (or every folder with --redo) gets a headless `claude` agent
running prompts/reuse_triage_agent.md, billed to the Anthropic API key (~/.config/ber/anthropic.env,
as scripts/run_repo_agents.py: same API slots, never more than 5 at once across scripts). The agent's
JSON result gives its cost and turns; one row per run goes to runs/reuse_agents/runs.csv, the
transcript to runs/reuse_agents/logs/<slug>.log. The note's header is checked afterwards.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_repo_agents as rra  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "runs" / "reuse_agents"
TOOLS = ["Read", "Write", "Glob", "Grep", "Bash"]
BLOCKED = rra.BLOCKED + ["WebFetch", "Bash(curl:*)", "Bash(wget:*)"]
FIELDS = {"Category": r"[ABC]", "Screen artefact": r"yes|no",
          "Explanation": r"quoted|public_dataset|shared_study|publisher_error|not_data|undisclosed_reuse|"
                         r"conflicting_claims|unclear",
          "Direction": r"later copied earlier|earlier copied later|common source|unclear",
          "Confidence": r"high|medium|low", "Worth reporting": r"yes|no"}


def check_note(p: Path) -> tuple[bool, dict]:
    if not p.exists():
        return False, {}
    t = p.read_text()
    got = {}
    for k, pat in FIELDS.items():
        m = re.search(rf"^{k}:\s*({pat})\s*$", t, re.M)
        if m:
            got[k] = m[1]
    return len(got) == len(FIELDS), got


def run_one(d: Path, model: str, ai_name: str, timeout: int) -> dict:
    prompt = rra.prompt_body("reuse_triage_agent.md").replace("{FOLDER}", str(d)).replace("{AI_NAME}", ai_name)
    key = rra.api_key()
    if not key:
        raise SystemExit(f"no API key in {rra.API_KEY_FILE}")
    e = rra.env()
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        e.pop(k, None)
    e["ANTHROPIC_API_KEY"] = key
    cmd = ["nice", "-n", "10", "claude", "--print", "--model", model, "--output-format", "json",
           "--permission-mode", "acceptEdits", "--allowedTools", *TOOLS, "--disallowedTools", *BLOCKED,
           "--add-dir", str(d)]
    log_path = OUT / "logs" / f"{d.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now().isoformat(timespec="seconds"), "folder": d.name, "model": model}
    with rra.agent_slot(True):
        t0 = time.time()
        try:
            r = subprocess.run(cmd, input=prompt, cwd=d, capture_output=True, text=True, timeout=timeout, env=e)
            out, rc = r.stdout, r.returncode
            with open(log_path, "a") as fh:
                fh.write(f"\n===== {row['time']} {model}\n{r.stdout}\n{r.stderr[-3000:]}\n")
        except subprocess.TimeoutExpired:
            out, rc = "", 124
    row["minutes"] = round((time.time() - t0) / 60, 1)
    row["rc"] = rc
    try:
        res = json.loads(out.strip().splitlines()[-1])
        row["cost_usd"] = round(res.get("total_cost_usd") or 0, 3)
        row["turns"] = res.get("num_turns")
    except Exception:  # noqa: BLE001
        row["cost_usd"], row["turns"] = "", ""
    ok, got = check_note(d / "reuse_triage.md")
    row["note_ok"] = ok
    row.update({k.lower().replace(" ", "_"): v for k, v in got.items()})
    new = not (OUT / "runs.csv").exists()
    with open(OUT / "runs.csv", "a", newline="") as fh:
        cols = ["time", "folder", "model", "minutes", "rc", "cost_usd", "turns", "note_ok", "category",
                "screen_artefact", "explanation", "direction", "confidence", "worth_reporting"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--ai-name", default="Claude Sonnet 5.5")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--timeout-min", type=int, default=25)
    a = ap.parse_args()
    ds = sorted(d for d in a.project.iterdir() if (d / "reuse_context.md").exists())
    if a.only:
        ds = [d for d in ds if d.name in a.only]
    if not a.redo:
        ds = [d for d in ds if not (d / "reuse_triage.md").exists()]
    print(f"{len(ds)} folder(s) to triage", flush=True)
    with ThreadPoolExecutor(min(a.parallel, rra.API_SLOTS)) as ex:
        rows = list(ex.map(lambda d: run_one(d, a.model, a.ai_name, a.timeout_min * 60), ds))
    cost = sum(r["cost_usd"] or 0 for r in rows if isinstance(r["cost_usd"], (int, float)))
    print(f"done: {len(rows)} runs, {sum(r['note_ok'] for r in rows)} notes ok, ${cost:.2f}")


if __name__ == "__main__":
    main()
