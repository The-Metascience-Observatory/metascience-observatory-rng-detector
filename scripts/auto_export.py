"""Follow running screens and add each newly positive article to the webapp review project.

Sheet runs (`rngdetect pmc-sheets`), file-set runs over archive members (`rngdetect fileset`,
--file-runs) and PMC PDF runs (`rngdetect pmc-pdfs`, --pdf-runs; the screened PDF is saved in the
paper folder) are followed alike.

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

--merge-into PROJECT (the PDF follower: rng_europepmc_screen): an article that already has a folder in
PROJECT gets no second folder here. Its PDF hits that repeat a block of that folder's findings are
dropped; any others are exported to a scratch folder and added to the existing folder's findings, PDF
and replay kit (`rngdetect.report.merge`), pushed under PROJECT. Logged in <state>.merges.jsonl, so the
folder's triage and repo can be refreshed.

Log lines go to stdout; additions are also appended to <state>.additions.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def hit_counts(run_dirs: list[Path], subdir: str = "sheets") -> dict[str, int]:
    """PMCID -> number of distinct hits across the runs (empty jsonl files are skipped cheaply).
    PDF and file-set runs ('pdfs', 'files') count only articles with a tier 1-2, non-jitter hit:
    the others make no finding, so they are not exported."""
    from rngdetect.report.workbench import _load_sheet_hits
    live = []
    for rd in run_dirs:
        d = rd / subdir
        if d.is_dir() and any(f.stat().st_size for f in d.glob("*.jsonl")):
            live.append(rd)
    if not live:
        return {}
    return {p: len(hs) for p, hs in _load_sheet_hits(live, subdir, min_tier_hit=subdir != "sheets").items()}


def all_counts(a) -> dict[str, int]:
    """Sheet, file-set and PDF hit counts per PMCID, summed (a change in any of them re-exports)."""
    out: dict[str, int] = {}
    for runs, sub in ((a.sheet_runs, "sheets"), (a.file_runs, "files"), (a.pdf_runs, "pdfs")):
        for p, n in hit_counts([Path(r) for r in runs or []], sub).items():
            out[p] = out.get(p, 0) + n
    return out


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
        from rngdetect.report.workbench import find_paper_dir
        folder = find_paper_dir(project, p["slug"])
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
                                sheet_runs=[Path(r) for r in a.sheet_runs or []],
                                pdf_runs=[Path(r) for r in a.pdf_runs or []],
                                file_runs=[Path(r) for r in a.file_runs or []],
                                triage=Path(a.triage) if a.triage else None, jobs=a.jobs, push=not a.no_push,
                                table_hits=not a.no_table_hits,
                                report_path=Path(a.state).with_suffix(".last_export.json"),
                                log=lambda m: log("  export: " + m))
    finally:
        ids.unlink()


def merge_existing(changed: list[str], counts: dict[str, int], a, state: dict) -> list[str]:
    """Handle the articles that already have a folder in --merge-into; return the others."""
    if not a.merge_into or not a.pdf_runs:
        return changed
    from rngdetect.report import merge
    from rngdetect.report.workbench import _load_sheet_hits
    target_project = Path(a.merge_into)
    folders = merge.folders_by_pmcid(target_project)
    mine = [p for p in changed if p in folders]
    if not mine:
        return changed
    pdf_hits = _load_sheet_hits([Path(r) for r in a.pdf_runs], "pdfs", min_tier_hit=True)
    merges_p = Path(a.state).with_suffix(".merges.jsonl")
    for p in mine:
        target = folders[p]
        hits = pdf_hits.get(p, [])
        new = merge.novel_hits(hits, merge.finding_blocks(target))
        rec = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pmcid": p,
               "folder": str(target), "n_pdf_hits": len(hits), "n_new": len(new)}
        try:
            if not new:
                rec["status"] = "covered"
                log(f"  {p}: already in {target}; its PDF hits repeat that folder's findings")
            else:
                with tempfile.TemporaryDirectory(prefix="pdf_merge_") as tmp:
                    tmp = Path(tmp)
                    run = tmp / "run"
                    (run / "pdfs").mkdir(parents=True)
                    with open(run / "pdfs" / "merge.jsonl", "w") as fh:
                        for h in new:
                            fh.write(json.dumps({k: v for k, v in h.items() if not k.startswith("_")}) + "\n")
                    src_run = Path(new[0]["_run_dir"])
                    for name in ("hit_pdfs", "run.json"):          # the saved PDFs and the run's settings
                        if (src_run / name).exists():
                            (run / name).symlink_to((src_run / name).resolve())
                    for shard in {h["context"].get("shard") for h in new}:  # unit stats: sequences searched
                        for suf in (".stats.json", ".done"):
                            f = src_run / "pdfs" / f"{shard}{suf}"
                            if shard and f.exists():
                                (run / "pdfs" / f.name).symlink_to(f.resolve())
                    from rngdetect.report.workbench import export_europepmc
                    ids = tmp / "ids.txt"
                    ids.write_text(p + "\n")
                    rep = export_europepmc(Path(a.europepmc), tmp / "project", pmcids=ids, pdf_runs=[run],
                                           table_hits=False, jobs=1, push=False,
                                           report_path=tmp / "report.json", log=lambda m: None)
                    if not rep["papers"]:
                        raise RuntimeError("the scratch export made no folder")
                    from rngdetect.report.workbench import find_paper_dir
                    scratch = find_paper_dir(tmp / "project", rep["papers"][0]["slug"])
                    r = merge.splice(target, scratch, corpus=target_project.resolve().name,
                                     push=not a.no_push, log=log)
                rec.update(status="merged", added=r["added"])
            state["exported"][p] = counts[p]
            state["failed"].pop(p, None)
        except Exception as e:  # noqa: BLE001
            import traceback
            where = traceback.extract_tb(e.__traceback__)[-1]
            rec.update(status="failed", error=f"{type(e).__name__}: {e} ({Path(where.filename).name}:{where.lineno})"[:300])
            state["failed"][p] = {"n": counts[p], "error": rec["error"]}
            log(f"  merge of {p} into {target} failed: {rec['error']}")
        with open(merges_p, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return [p for p in changed if p not in folders]


def save_state(path: Path, state: dict) -> None:
    """Written to a temporary file and renamed, so a crash cannot leave half a state file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, path)


def export_each(changed: list[str], a) -> tuple[dict, dict[str, str]]:
    """Export `changed` in one call; if that fails, one article at a time, so a single bad article
    cannot stop the others. Returns the combined report and {pmcid: error} for the ones that failed."""
    try:
        return export(changed, a), {}
    except Exception as e:  # noqa: BLE001
        log(f"  export of {len(changed)} article(s) failed ({type(e).__name__}: {e}); retrying one at a time")
    rep = {"papers": [], "n_findings": 0, "pushed": None}
    failed: dict[str, str] = {}
    for p in changed:
        try:
            r = export([p], a)
        except Exception as e:  # noqa: BLE001
            failed[p] = f"{type(e).__name__}: {e}"[:300]
            log(f"  export of {p} failed: {failed[p]}")
            continue
        rep["papers"] += r["papers"]
        rep["n_findings"] += r["n_findings"]
        if r.get("pushed"):
            rep["pushed"] = {"runs": ((rep["pushed"] or {}).get("runs") or 0) + (r["pushed"].get("runs") or 0)}
    return rep, failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--europepmc", required=True, help="phase 1 table run (its manifests locate article XML)")
    ap.add_argument("--sheet-runs", nargs="*", default=[])
    ap.add_argument("--file-runs", nargs="*", default=[], help="`rngdetect fileset` runs (archive members)")
    ap.add_argument("--pdf-runs", nargs="*", default=[], help="`rngdetect pmc-pdfs` runs (PDF kept in the paper folder)")
    ap.add_argument("--triage")
    ap.add_argument("--state", required=True)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--follow", nargs="*", default=[])
    ap.add_argument("--fetch-pdfs", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-table-hits", action="store_true",
                    help="leave the table run's own hits out: for the PDF project (rng_europepmc_screen_pdfs)")
    ap.add_argument("--merge-into", help="project whose existing paper folders receive these hits instead of a new folder")
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    state_p = Path(a.state)
    adds_p = state_p.with_suffix(".additions.jsonl")
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    state.setdefault("exported", {})
    state.setdefault("not_exported", {})      # no article XML found; retried only if its hits change
    state.setdefault("failed", {})            # the export raised: {pmcid: {"n": hits, "error": ...}}; retried likewise
    if a.init:
        state["exported"] = all_counts(a)
        save_state(state_p, state)
        log(f"init: {len(state['exported'])} article(s) recorded as already exported")
        return
    log(f"following {', '.join(a.sheet_runs + a.file_runs + a.pdf_runs)} -> {a.project}; "
        f"{len(state['exported'])} article(s) already exported")
    while True:
        last = bool(a.follow) and not unit_active(a.follow)
        counts = all_counts(a)
        changed = sorted(p for p, n in counts.items()
                         if state["exported"].get(p) != n and state["not_exported"].get(p) != n
                         and state["failed"].get(p, {}).get("n") != n)
        if changed:
            log(f"{len(changed)} article(s) with new hits: {', '.join(changed[:20])}")
            changed = merge_existing(changed, counts, a, state)
            save_state(state_p, state)
        if changed:
            rep, failed = export_each(changed, a)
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
                        state["failed"].pop(p, None)
            for p, err in failed.items():
                state["failed"][p] = {"n": counts[p], "error": err}
            missing = [p for p in changed if p not in exported and p not in failed]
            for p in missing:
                state["not_exported"][p] = counts[p]
            save_state(state_p, state)
            log(f"added/updated {len(exported)} paper(s), {rep['n_findings']} finding(s)"
                + (f"; pushed {rep['pushed'].get('runs')} run(s)" if rep.get("pushed") else "")
                + (f"; PDFs {pdfs['installed']}/{pdfs['requested']}" if pdfs else "")
                + (f"; NOT EXPORTED (no article XML found): {', '.join(missing)}" if missing else "")
                + (f"; FAILED (see the lines above; retried when their hits change): {', '.join(failed)}" if failed else ""))
        if last:
            log("followed units finished; final pass done")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
