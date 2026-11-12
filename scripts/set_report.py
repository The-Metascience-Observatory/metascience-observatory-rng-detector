"""Coverage and hits of an author-set screen (rngdetect fileset / screen runs), per paper.

    python scripts/set_report.py PROJECT WORK_DIR OUT_DIR --fileset LABEL=RUN_DIR[:INDEX_NOTE] ...
                                 [--screen LABEL=RUN_DIR ...] [--primary LABEL ...]

PROJECT is the folder of paper folders, WORK_DIR the output of scripts/set_prepare.py (inventory,
seed scan, extracted archives). Writes OUT_DIR/coverage.csv (one row per paper), OUT_DIR/files.csv
(one row per file with what each run did with it), OUT_DIR/hits.csv and OUT_DIR/report_data.json.

`--primary` names the fileset runs whose sequence counts describe coverage (each file counted
once); the other runs are further passes over the same files against other indexes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path


def paper_of(path: str, roots: list[Path]) -> str:
    p = Path(path)
    for r in roots:
        try:
            return p.relative_to(r).parts[0]
        except ValueError:
            continue
    return ""


def load_fileset(run: Path) -> tuple[list[dict], list[dict], dict]:
    stats = [json.loads(f.read_text()) for f in sorted((run / "files").glob("*.stats.json"))]
    hits = []
    for f in sorted((run / "files").glob("*.jsonl")):
        if f.stat().st_size:
            hits += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    info = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    return stats, hits, info


def load_screen(run: Path) -> list[dict]:
    out = []
    for f in sorted(run.glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except ValueError:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--fileset", nargs="*", default=[])
    ap.add_argument("--screen", nargs="*", default=[])
    ap.add_argument("--primary", nargs="*", default=[])
    a = ap.parse_args()
    project, work, out = Path(a.project).resolve(), Path(a.work).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = [project, work / "archives", work / "converted"]

    inv = list(csv.DictReader(open(work / "inventory.csv")))
    papers = sorted(p.name for p in project.iterdir() if p.is_dir())
    files: dict[str, dict] = {}
    for r in inv:
        if r["paper"]:
            files[r["path"]] = {"paper": r["paper"], "path": r["path"], "ext": r["ext"], "bytes": int(r["bytes"]),
                                "class": r["class"], "from_archive": r["origin"] if r["origin"].startswith("/") else ""}

    runs, all_hits = {}, []
    for spec in a.fileset:
        label, _, rest = spec.partition("=")
        run_dir, _, note = rest.partition(":")
        stats, hits, info = load_fileset(Path(run_dir))
        runs[label] = {"kind": "fileset", "dir": run_dir, "note": note, "index": info.get("index"),
                       "n_streams": info.get("n_streams"), "margin_bits": info.get("margin_bits"),
                       "n_files": len(stats), "n_papers": len({s["paper"] for s in stats}),
                       "sequences": sum(s["sequences"] for s in stats), "eligible": sum(s["eligible"] for s in stats),
                       "by_kind": dict(sum((Counter(s.get("by_kind", {})) for s in stats), Counter())),
                       "file_errors": sum(1 for s in stats if s.get("file_error") or s.get("error")),
                       "rows_skipped": sum(s.get("rows_skipped", 0) for s in stats), "n_hits": len(hits)}
        for s in stats:
            s["file"] = os.path.abspath(s["file"])          # runs may have been given relative roots
            f = files.setdefault(s["file"], {"paper": s["paper"], "path": s["file"], "ext": Path(s["file"]).suffix.lower(),
                                             "bytes": s.get("bytes", 0), "class": "screen", "from_archive": ""})
            f[f"{label}_sequences"] = s["sequences"]
            f[f"{label}_eligible"] = s["eligible"]
            err = s.get("file_error") or s.get("error") or s.get("skipped") or ""
            if err:
                f[f"{label}_error"] = err[:160]
        for h in hits:
            all_hits.append({"run": label, "paper": h["context"].get("paper") or h["context"].get("pmcid"),
                             "file": h["context"].get("file") or h.get("file"), "tier": h["tier"], "kind": h["kind"],
                             "generator": h["generator"], "seed": h["seed"], "offset": h["offset"], "n": h["n"],
                             "excess_bits": round(h["excess_bits"], 1), "family": h.get("family"),
                             "locator": h.get("locator"), "source_kind": h.get("source_kind")})
    for spec in a.screen:
        label, _, run_dir = spec.partition("=")
        res = load_screen(Path(run_dir))
        nh = 0
        for r in res:
            r["file"] = os.path.abspath(r["file"])
            f = files.setdefault(r["file"], {"paper": paper_of(r["file"], roots), "path": r["file"],
                                             "ext": Path(r["file"]).suffix.lower(), "bytes": 0, "class": "screen",
                                             "from_archive": ""})
            f[f"{label}_sequences"] = r.get("n_sequences") or 0
            if r.get("error"):
                f[f"{label}_error"] = str(r["error"])[:160]
            for h in r.get("hits", []):
                nh += 1
                all_hits.append({"run": label, "paper": f["paper"], "file": r["file"], "tier": h["tier"], "kind": h["kind"],
                                 "generator": h["generator"], "seed": h["seed"], "offset": h.get("offset"), "n": h["n"],
                                 "excess_bits": round(h.get("excess_bits") or 0, 1), "family": h.get("family"),
                                 "locator": h.get("locator"), "source_kind": h.get("source_kind")})
        stats_kind = Counter()
        for r in res:
            for k, v in (r.get("sequence_stats") or {}).items():
                stats_kind[k] += (v or {}).get("n_ge_8", 0) if isinstance(v, dict) else 0
        runs[label] = {"kind": "screen", "dir": run_dir, "n_files": len(res),
                       "n_papers": len({paper_of(r["file"], roots) for r in res}),
                       "sequences": sum(r.get("n_sequences") or 0 for r in res), "by_kind": dict(stats_kind),
                       "file_errors": sum(1 for r in res if r.get("error")),
                       "errors": dict(Counter(str(r["error"])[:60] for r in res if r.get("error"))), "n_hits": nh,
                       "options": res[0].get("options") if res else None}

    primary = a.primary or [l for l, r in runs.items() if r["kind"] == "fileset"][:1]
    labels = list(runs)
    by_paper = defaultdict(list)
    for f in files.values():
        by_paper[f["paper"]].append(f)
    hits_by_paper = defaultdict(list)
    for h in all_hits:
        hits_by_paper[h["paper"]].append(h)

    cov = []
    for p in papers:
        fs = by_paper.get(p, [])
        seq = sum(f.get(f"{l}_sequences", 0) for f in fs for l in primary)
        screened = [f for f in fs if any(f"{l}_sequences" in f for l in labels)]
        unread = [f for f in fs if any(f.get(f"{l}_error") for l in labels)]
        ext = Counter(f["ext"] for f in fs)
        hs = hits_by_paper.get(p, [])
        cov.append({"paper": p, "files": len(fs),
                    "pdf": ext[".pdf"], "xml_html": ext[".xml"] + ext[".html"] + ext[".htm"],
                    "data_files": sum(ext[e] for e in (".csv", ".xlsx", ".xls", ".xlsm", ".tsv", ".sav", ".zsav", ".dta",
                                                        ".rds", ".rdata", ".rda", ".por", ".sas7bdat", ".xpt", ".mat")),
                    "word": ext[".docx"] + ext[".doc"], "images": sum(ext[e] for e in (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")),
                    "code": sum(1 for f in fs if f["class"] == "code"), "archives": sum(1 for f in fs if f["class"] == "archive"),
                    "files_screened": len(screened), "sequences_screened": seq,
                    "files_unreadable": len(unread), "files_not_screenable": sum(1 for f in fs if f["class"] == "skip"),
                    "hits_tier1": sum(1 for h in hs if h["tier"] == 1), "hits_tier2": sum(1 for h in hs if h["tier"] == 2),
                    "hits_tier3": sum(1 for h in hs if h["tier"] == 3)})
    with open(out / "coverage.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(cov[0]))
        w.writeheader()
        w.writerows(cov)
    cols = ["paper", "path", "ext", "bytes", "class", "from_archive"] + [f"{l}_{k}" for l in labels for k in ("sequences", "eligible", "error")]
    with open(out / "files.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(files.values(), key=lambda f: (f["paper"], f["path"])))
    with open(out / "hits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["run", "paper", "file", "tier", "kind", "generator", "seed", "offset", "n", "excess_bits",
                                "family", "locator", "source_kind"])
        w.writeheader()
        w.writerows(all_hits)

    n_seq = sum(runs[l]["sequences"] for l in primary)
    screenable = [f for f in files.values() if f["class"] == "screen"]
    junk = lambda f: Path(f["path"]).name.startswith(("._", "~$", "."))      # macOS resource forks, Word lock files
    never = [f for f in screenable if not junk(f) and not any(f"{l}_sequences" in f for l in labels)]
    data = {
        "project": str(project), "n_papers": len(papers), "n_files": len(files),
        "papers_with_any_screened_file": sum(1 for c in cov if c["files_screened"]),
        "papers_with_sequences": sum(1 for c in cov if c["sequences_screened"]),
        "papers_with_no_files_at_all": sum(1 for c in cov if not c["files"]),
        "papers_with_pdf": sum(1 for c in cov if c["pdf"]), "papers_with_data_files": sum(1 for c in cov if c["data_files"]),
        "primary_runs": primary, "sequences_primary": n_seq,
        "set_margin_bits": round(10 + math.log2(max(n_seq, 1)), 1),
        "runs": runs, "n_hits": len(all_hits), "hits_by_run": dict(Counter(h["run"] for h in all_hits)),
        "by_class": dict(Counter(f["class"] for f in files.values())),
        "screenable_files_never_screened": len(never),
        "screenable_never_screened_by_ext": dict(Counter(f["ext"] for f in never)),
        "junk_files_ignored": sum(1 for f in screenable if junk(f)),
        "unreadable": sorted({(f["paper"], Path(f["path"]).name, f.get(f"{l}_error"))
                              for f in files.values() for l in labels if f.get(f"{l}_error")}),
        "not_screenable_by_ext": dict(Counter(f["ext"] for f in files.values() if f["class"] == "skip").most_common(15)),
    }
    (out / "report_data.json").write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps({k: v for k, v in data.items() if k not in ("runs", "unreadable")}, indent=1))
    for l, r in runs.items():
        print(l, {k: r[k] for k in ("n_files", "n_papers", "sequences", "file_errors", "n_hits")})


if __name__ == "__main__":
    main()
