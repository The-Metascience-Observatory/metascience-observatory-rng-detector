"""Follow running spreadsheet screens and add each newly positive article to the webapp review project.

Every --interval seconds this reads the hits of the --sheet-runs (`rngdetect pmc-sheets` run dirs; a
run dir that does not exist yet is simply empty) and compares the hit count per PMCID with the state
file. Articles that are new, or whose hit count changed, are exported with the same code as
`rngdetect export-workbench --europepmc ... --pmc-sheets ... --push` restricted to those PMCIDs:
their paper folder (article XML, metadata, the hit spreadsheets) and its single rng run are written
into --project and pushed to the local database, which the webapp syncs from. Papers already in the
project with unchanged hits are not rewritten.

--fetch-pdfs also fetches the article PDF of each newly added paper from the PMC Open Access
bucket on AWS (scripts/fetch_pmc_pdfs.py: MD5-checked, public, no key) as `<folder>/<folder>.pdf`.

--follow UNIT [UNIT ...]: exit after one last pass once none of these systemd --user units is
active or activating. --init records the current hits as already exported and exits.

Log lines go to stdout; additions are also appended to <state>.additions.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def hit_counts(run_dirs: list[Path]) -> dict[str, int]:
    """PMCID -> number of distinct sheet hits across the runs (empty jsonl files are skipped cheaply)."""
    from rngdetect.report.workbench import _load_sheet_hits
    live = []
    for rd in run_dirs:
        d = rd / "sheets"
        if d.is_dir() and any(f.stat().st_size for f in d.glob("*.jsonl")):
            live.append(rd)
    return {p: len(hs) for p, hs in _load_sheet_hits(live).items()} if live else {}


def unit_active(units: list[str]) -> bool:
    for u in units:
        r = subprocess.run(["systemctl", "--user", "is-active", u], capture_output=True, text=True)
        if r.stdout.strip() in ("active", "activating", "reloading"):
            return True
    return False


def fetch_pdfs(papers: list[dict], project: Path) -> dict:
    """Article PDFs of the newly added papers from the PMC Open Access bucket (`fetch_pmc_pdfs`).

    Each folder's provenance names the PMCID; the bucket's record names the PDF and its MD5, and
    the file is installed as `<folder>/<folder>.pdf` only if the MD5 matches and it is a real PDF.
    Folders that already have a PDF, or whose article is not in the open-access set, are left alone.
    """
    from fetch_pmc_pdfs import fetch_one          # scripts/ is sys.path[0] when run as a script
    out = {"requested": 0, "installed": 0}
    for p in papers:
        folder = project / p["slug"]
        if not folder.is_dir() or any(folder.glob("*.pdf")):
            continue
        out["requested"] += 1
        try:
            status = fetch_one(folder, dry_run=False)
        except Exception as e:  # network: report, retried when the paper's hits next change
            status = f"error ({type(e).__name__}: {e})"
        if status == "fetched":
            out["installed"] += 1
        else:
            log(f"  pdf {p['slug']}: {status}")
        time.sleep(0.5)
    return out


def export(changed: list[str], a) -> dict:
    from rngdetect.report.workbench import export_europepmc
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(changed) + "\n")
        ids = Path(f.name)
    try:
        return export_europepmc(Path(a.europepmc), Path(a.project), pmcids=ids,
                                sheet_runs=[Path(r) for r in a.sheet_runs],
                                triage=Path(a.triage) if a.triage else None, jobs=a.jobs, push=not a.no_push,
                                report_path=Path(a.state).with_suffix(".last_export.json"),
                                log=lambda m: log("  export: " + m))
    finally:
        ids.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--europepmc", required=True, help="phase 1 table run (its manifests locate article XML)")
    ap.add_argument("--sheet-runs", nargs="+", required=True)
    ap.add_argument("--triage")
    ap.add_argument("--state", required=True)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--follow", nargs="*", default=[])
    ap.add_argument("--fetch-pdfs", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    state_p = Path(a.state)
    adds_p = state_p.with_suffix(".additions.jsonl")
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    state.setdefault("exported", {})
    state.setdefault("not_exported", {})      # no article XML found; retried only if its hits change
    if a.init:
        state["exported"] = hit_counts([Path(r) for r in a.sheet_runs])
        state_p.write_text(json.dumps(state, indent=1))
        log(f"init: {len(state['exported'])} article(s) recorded as already exported")
        return
    log(f"following {', '.join(a.sheet_runs)} -> {a.project}; {len(state['exported'])} article(s) already exported")
    while True:
        last = bool(a.follow) and not unit_active(a.follow)
        counts = hit_counts([Path(r) for r in a.sheet_runs])
        changed = sorted(p for p, n in counts.items()
                         if state["exported"].get(p) != n and state["not_exported"].get(p) != n)
        if changed:
            log(f"{len(changed)} article(s) with new hits: {', '.join(changed[:20])}")
            rep = export(changed, a)
            exported = {p["pmcid"]: p for p in rep["papers"]}
            pdfs = fetch_pdfs(list(exported.values()), Path(a.project)) if a.fetch_pdfs else None
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with open(adds_p, "a") as f:
                for p in changed:
                    if p in exported:
                        state["exported"][p] = counts[p]
                        e = exported[p]
                        f.write(json.dumps({"at": now, "pmcid": p, "slug": e["slug"], "doi": e["doi"],
                                            "n_findings": e["n_findings"], "n_sheet_hits": counts[p]}) + "\n")
            state_p.write_text(json.dumps(state, indent=1))
            missing = [p for p in changed if p not in exported]
            for p in missing:
                state["not_exported"][p] = counts[p]
            state_p.write_text(json.dumps(state, indent=1))
            log(f"added/updated {len(exported)} paper(s), {rep['n_findings']} finding(s)"
                + (f"; pushed {rep['pushed'].get('runs')} run(s)" if rep.get("pushed") else "")
                + (f"; PDFs {pdfs['installed']}/{pdfs['requested']}" if pdfs else "")
                + (f"; NOT EXPORTED (no article XML found): {', '.join(missing)}" if missing else ""))
        if last:
            log("followed units finished; final pass done")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
