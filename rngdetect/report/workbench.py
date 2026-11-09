"""Export screening results to the forensic-metascience workbench (findings-v2).

Each screened paper becomes one track-only run in its own folder,
`<paper>/forensic_review_rng/findings.v2.json` (+ `run_meta.json`): producer and
run kind `rng_track` (toolkit 1.101.0), a component run that the workbench shows
beside the paper's review and never selects as the review.

Rules this follows (the toolkit's findings-v2 contract and LESSONS):
- a screened paper with nothing testable is `refused` on the `rng_track` channel,
  never an empty result that reads as cleared; a read failure is `unknown`;
- one row per (file, place, generator family, seed) -- a 16-group figure is one
  finding listing its blocks, not sixty rows;
- every row is QUARANTINED with the detector's own reason: a match proves the
  values came from a seeded generator, not that the paper misrepresents them
  (simulation and illustration figures are legitimate), and real-world
  precision is not measured yet;
- the run date is the screening timestamp recorded in each result, never a file
  date.

Two kinds of run are exported:
- a per-file screening run (`rngdetect screen` / `batch`: one JSON per PDF or spreadsheet
  inside an existing project's paper folders), rows anchored by `page_bbox`;
- a Europe PMC table run (`rngdetect europepmc`, `--europepmc`): the articles with hits have
  no paper folder yet, so each one is created from its shard (`<slug>/<slug>.xml`, the
  toolkit's `metadata.json`, a provenance sidecar) and its rows are anchored by `table_cell`
  in the toolkit's own addressing, each cell verified by value against the toolkit's table
  parser before it is written (`computed.table_grid.unplaced` counts the ones that were not).
  The HTML table reviewer's verdict CSV (`--verdicts`) becomes run-scoped reviews.

Needs the toolkit importable (`forensic_metascience_ai_toolkit` >= 1.101.0):
    PYTHONPATH=<toolkit>/src:<this checkout> <toolkit python> -m rngdetect.cli \
        export-workbench RUN_DIR PROJECT_ROOT [--push]
    ... export-workbench --europepmc RUN_DIR PROJECT_ROOT [--pmcids FILE] [--verdicts CSV] [--push]
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

RUN_DIR_NAME = "forensic_review_rng"
PRODUCER = "rng_track"
CHANNEL = "rng_track"
TIER_SEVERITY = {1: 3, 2: 2}          # quarantined rows never exceed QUARANTINE_CAP (3)
MAX_BLOCKS_LISTED = 40
SAMPLE_VALUES = 20
MAX_CELL_ANCHORS = 60                 # producer anchors per row (best block's cells)
GRID_MAX_ROWS, GRID_MAX_COLS, GRID_MAX_BYTES = 80, 30, 32 * 1024
EPMC_SOURCE = "europepmc_oa_fulltext_xml"
# The HTML table reviewer's verdict tokens -> the toolkit's `RNG_DECISIONS`.
VERDICT_MAP = {"real_data": "true_issue", "disclosed_sim": "disclosed_simulation",
               "random_algo": "random_algorithm", "artefact": "artefact", "unsure": "unsure"}

QUARANTINE_REASON = (
    "rngdetect: a new deterministic detector. A match shows that these values equal "
    "the output of a seeded random-number generator; it does not show that the paper "
    "presents them as measured data (simulation and illustration figures are "
    "legitimate). Synthetic benchmark 18/18, but precision on real papers is not yet "
    "measured, so read the figure and its caption before treating this as evidence.")

_GEN_PHRASE = {
    "numpy_legacy": ("NumPy", "np.random.seed({s})"),
    "numpy_pcg64": ("NumPy", "np.random.default_rng({s})"),
    "numpy_mt19937": ("NumPy", "Generator(MT19937({s}))"),
    "python_random": ("Python", "random.seed({s})"),
    "r_mt": ("R", "set.seed({s})"),
    "matlab": ("MATLAB", "rng({s})"),
    "stata_mt64": ("Stata", "set seed {s}"),
    "stata_kiss32": ("Stata (13 or earlier)", "set seed {s}"),
}


def _toolkit():
    try:
        from forensic_metascience_ai_toolkit import findings_v2
        from forensic_metascience_ai_toolkit.core import prompts
    except ImportError as e:  # pragma: no cover - environment message
        raise SystemExit(
            "export-workbench needs the forensic-metascience toolkit importable "
            "(put <toolkit>/src on PYTHONPATH and use its interpreter): " + str(e))
    if "rng_track" not in prompts.PRODUCERS:
        raise SystemExit("the importable toolkit predates producer `rng_track` (needs >= 1.101.0)")
    return findings_v2, prompts


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _page_of(locator: str) -> int | None:
    parts = (locator or "").split()
    if len(parts) >= 2 and parts[0] == "page" and parts[1].isdigit():
        return int(parts[1])
    return None


def _image_index(locator: str) -> int | None:
    parts = (locator or "").split()
    if "image" in parts:
        i = parts.index("image")
        if i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _table_label(hit: dict) -> str:
    ctx = hit.get("context") or {}
    return ctx.get("table_label") or hit.get("locator") or ctx.get("table_id") or "table"


def _where(hit: dict, file: Path) -> str:
    page = _page_of(hit.get("locator", ""))
    kind = hit.get("source_kind")
    if kind == "jats_table":
        return f"{_table_label(hit)}, {hit.get('axis')} '{hit.get('family')}'"
    if kind == "tabular":
        sheet = (hit.get("locator") or "").replace("sheet ", "").strip()
        label = hit.get("family") or "column"
        return f"{file.name}{' sheet ' + sheet if sheet else ''}, {hit.get('axis')} '{label}'"
    if page is not None:
        return f"Page {page}" + (" (raster figure)" if kind == "pdf_image" else "")
    return file.name


def _page_bbox_anchor(hit: dict, file: Path) -> tuple[dict | None, str | None]:
    """(anchor, anchor_problem). Vector hits carry a bbox in PDF points; raster
    hits carry pixel coordinates mapped through the image's placement."""
    page = _page_of(hit.get("locator", ""))
    bbox = hit.get("bbox")
    kind = hit.get("source_kind")
    if kind == "jats_table":
        # Table hits have no page: `_table_row` anchors them cell by cell (`_cell_anchors`).
        return None, "a table hit is anchored by cell, not by page"
    if kind == "tabular":
        return None, ("spreadsheet value positions: the extractor keeps the column but "
                      "not the row numbers of the matched values")
    if page is None or not bbox:
        return None, "no page or extent was recorded for this match"
    pad = 3.0
    if kind == "pdf_vector":
        x0, y0, x1, y1 = bbox
        return {"kind": "page_bbox", "file": file.name, "page": page,
                "bbox": [round(x0 - pad, 2), round(y0 - pad, 2), round(x1 + pad, 2), round(y1 + pad, 2)]}, None
    if kind == "pdf_image":
        try:
            import fitz
            doc = fitz.open(str(file))
            pg = doc[page - 1]
            info = pg.get_images(full=True)[(_image_index(hit.get("locator", "")) or 1) - 1]
            rects = pg.get_image_rects(info[0])
            if not rects:
                return None, "the matched image has no placement on its page"
            r, w, h = rects[0], info[2], info[3]
            sx, sy = r.width / w, r.height / h
            x0, y0, x1, y1 = bbox
            return {"kind": "page_bbox", "file": file.name, "page": page,
                    "bbox": [round(r.x0 + x0 * sx - pad, 2), round(r.y0 + y0 * sy - pad, 2),
                             round(r.x0 + x1 * sx + pad, 2), round(r.y0 + y1 * sy + pad, 2)]}, None
        except Exception as e:  # noqa: BLE001
            return None, f"image placement could not be read: {type(e).__name__}"
    return None, f"no page anchor for source kind {kind!r}"


def _group_key(hit: dict) -> tuple:
    """(file, place, generator family, seed). A table hit's place is its table id: two tables
    can share a label, and one table's column and row hits belong to one finding."""
    place = hit.get("locator")
    if hit.get("source_kind") == "jats_table":
        place = "table:" + str((hit.get("context") or {}).get("table_id"))
    return (hit.get("file"), place, hit.get("generator", "").split(":")[0], hit.get("seed"))


def _blocks(hits: list[dict]) -> list[dict]:
    """Distinct matched blocks (a family and its own cluster can match the same draws)."""
    seen, out = set(), []
    for h in sorted(hits, key=lambda h: (h["tier"], -h["n"])):
        key = (h["generator"], h["offset"], h["axis"], h["family"], h["n"])
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _row(hits: list[dict], file: Path, version: str, code_sha: str) -> dict:
    """One finding from one group of hits, by source kind."""
    if hits[0].get("source_kind") == "jats_table":
        return _table_row(hits, file, version, code_sha)
    return _figure_row(hits, file, version, code_sha)


def _figure_row(hits: list[dict], file: Path, version: str, code_sha: str) -> dict:
    from .replay import replay_script
    blocks = _blocks(hits)
    best = blocks[0]
    gen_base = best["generator"].split(":")[0]
    lang, call = _GEN_PHRASE.get(gen_base, (gen_base, f"seed {{s}}"))
    seed_call = call.format(s=best["seed"])
    n_values = sum(b["n"] for b in blocks if b["role_hint"] != "jitter")
    ordered = any(b["kind"] in ("ordered", "trend") for b in blocks)
    trend = best["kind"] == "trend"
    paired = best["kind"] == "paired"
    where = _where(best, file)
    tier = min(b["tier"] for b in blocks)
    page = _page_of(best.get("locator", ""))
    if best["source_kind"] == "tabular":
        what = f"{n_values} values"
    else:
        what = f"{n_values} plotted values"
    title = f"{where}: {what} reproduce {lang} {seed_call} draws"
    how = ("point for point, in the order the values are stored" if ordered
           else "as a set, sorted (the order was shuffled or not recorded)")
    if paired:
        ex = best.get("extra") or {}
        how = (f"as (x, y) pairs: {ex.get('matched')} of {ex.get('n_drawn')} generated points land on "
               f"plotted markers (drawing order not recorded; x and y come from consecutive blocks "
               f"of the same stream)")
    if trend:
        ex = best.get("extra") or {}
        how += (f", after removing a polynomial trend of degree {ex.get('trend_degree')} in "
                f"{ex.get('covariate')} (values = trend + scaled draws)")
    desc = (f"{where}: {n_values} values in {len(blocks)} block(s) equal, {how}, an affine "
            f"image of the draws a {lang} generator emits after {seed_call} "
            f"(largest residual {best['rel_resid']:.1e} of the value range; a chance match this "
            f"close is expected about 10^{best['log10_chance']:.0f} times across the whole search). "
            "An innocent explanation exists when the figure shows simulated or illustrative "
            "data: check whether the paper says so before reading it as measured data.")
    anchor, problem = _page_bbox_anchor(best, file)
    blocks_listed = [{k: b.get(k) for k in ("tier", "kind", "generator", "seed", "offset", "n",
                                            "obs_start", "obs_end", "axis", "family", "scope",
                                            "role_hint", "rel_resid", "excess_bits", "log10_chance",
                                            "loc", "scale")}
                     for b in blocks[:MAX_BLOCKS_LISTED]]
    row = {
        "slug": f"rng_{'p' + str(page) if page else 'f'}_{gen_base}_{best['seed']}",
        "producer": PRODUCER,
        "technique": "no_tool_exists",
        "computed_by": "deterministic_track",
        "title": title,
        "description": desc,
        "location": where + (f", {best['axis']} axis" if best["source_kind"] != "tabular" else ""),
        "outcome": "problem",
        "provisional_severity": TIER_SEVERITY[tier],
        "severity_is_provisional": True,
        "impossible": False,
        "quarantined": True,
        "quarantine_reason": QUARANTINE_REASON,
        "inputs": {"file": file.name, "page": page, "generator": best["generator"], "seed": best["seed"],
                   "stream_position": best["offset"], "n_values": n_values, "n_blocks": len(blocks),
                   "match_kind": "trend" if trend else ("paired" if paired else ("ordered" if ordered else "sorted")), "tier": tier,
                   "excess_bits": round(best["excess_bits"], 1),
                   "log10_chance": round(best["log10_chance"], 1)},
        "reported": {"observed_first_values": [round(v, 6) for v in best["observed"][:SAMPLE_VALUES]],
                     "units": "data units" if best.get("observed_data_units") else "source coordinates"},
        "computed": {"generated_first_values": [round(v, 6) for v in best["generated"][:SAMPLE_VALUES]],
                     "blocks": blocks_listed,
                     "n_blocks_not_listed": max(0, len(blocks) - MAX_BLOCKS_LISTED),
                     "replay": replay_script(blocks)},
        "anchors": [anchor] if anchor else [],
        "notes": (f"Reproduce with: rngdetect screen '{file.name}' (rngdetect {version}, "
                  f"code {code_sha}). The replay in `computed.replay` regenerates the matched "
                  "values; `computed.blocks` lists every matched block."),
        "reproduction_kind": "no_command_applies",
    }
    if problem:
        row["anchor_problem"] = problem
    return row


def _tested(result: dict) -> int:
    """Sequences the matcher actually searched (raster families must be plausible markers)."""
    stats = result.get("sequence_stats") or {}
    n = 0
    for kind, d in stats.items():
        if kind in ("pdf_image", "raster"):
            n += int(d.get("plausible_families", 0))
        else:
            n += int(d.get("n_ge_8", 0))
    return n


def _channel(results: list[dict], n_tier3: int, version: str) -> tuple[str, str]:
    errors = [r for r in results if r.get("error")]
    if errors and len(errors) == len(results):
        return "unknown", "screening failed: " + "; ".join(
            f"{Path(r['file']).name}: {str(r['error'])[:160]}" for r in errors[:3])
    tested = sum(_tested(r) for r in results if not r.get("error"))
    n_files = len(results) - len(errors)
    parts = []
    for r in results:
        if r.get("error"):
            continue
        st = r.get("sequence_stats") or {}
        if "jats_table" in st:
            jt = st["jats_table"]
            parts.append(f"{Path(r['file']).name}: {jt.get('tables', 0)} table(s) with cells, "
                         f"{jt.get('n_ge_8', 0)} numeric column(s)/row(s) of 8 or more values searched")
            continue
        vec = st.get("pdf_vector", {}).get("families", 0) + st.get("svg", {}).get("families", 0)
        img = st.get("pdf_image", {}).get("plausible_families", 0) + st.get("raster", {}).get("plausible_families", 0)
        tab = st.get("tabular", {}).get("n_ge_8", 0)
        parts.append(f"{Path(r['file']).name}: {vec} vector marker families, {img} plausible "
                     f"raster marker families, {tab} numeric columns")
    unit = "article(s)" if any("jats_table" in (r.get("sequence_stats") or {}) for r in results) else "file(s)"
    detail = f"rngdetect {version} screened {n_files} {unit}. " + "; ".join(parts)
    if errors:
        detail += f". {len(errors)} file(s) failed: " + "; ".join(
            f"{Path(r['file']).name}: {str(r['error'])[:120]}" for r in errors[:3])
    if n_tier3:
        detail += f". {n_tier3} weak or jitter-axis match(es) not filed as findings (tier 3)"
    if tested == 0:
        return "refused", ("nothing testable: no plotted point clouds or numeric columns the "
                           "detector can search (a table needs 8 or more numbers in a column, or in a "
                           "row of a wide table). " + detail)
    return "ran", detail


def build_document(paper_dir: Path, results: list[dict]) -> tuple[dict, dict]:
    findings_v2, _ = _toolkit()
    from .. import __version__
    from ..provenance import code_sha256
    code_sha = code_sha256()[:16]
    paper_id = paper_dir.name
    groups: dict[tuple, list[dict]] = defaultdict(list)
    n_tier3 = 0
    for r in results:
        for h in r.get("hits") or []:
            if h["tier"] <= 2 and h.get("role_hint") != "jitter":
                groups[_group_key(h)].append(h)
            else:
                n_tier3 += 1
    rows = [_row(hs, Path(key[0]), __version__, code_sha) for key, hs in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    seen_slugs: dict[str, int] = {}
    for row in rows:
        k = seen_slugs.get(row["slug"], 0)
        seen_slugs[row["slug"]] = k + 1
        if k:
            row["slug"] += f"_{k + 1}"
        row["title"] = findings_v2.clip(row["title"], findings_v2.TITLE_MAX)
        row["description"] = findings_v2.clip(row["description"], 700)
    findings_v2.assign_finding_ids(rows, paper_id)
    findings_v2.clamp_provisionals(rows)
    for row in rows:                        # adjudicator never runs on a track-only run (spec 10)
        row["severity"] = row["provisional_severity"]
    state, detail = _channel(results, n_tier3, __version__)
    metadata = {}
    try:
        metadata = json.loads((paper_dir / "metadata.json").read_text())
    except (OSError, ValueError):
        pass
    analysed = sorted(r["analysed_at"] for r in results if r.get("analysed_at"))
    analysed_at = analysed[-1] if analysed else None
    index = next((r.get("provenance", {}).get("index") for r in results
                  if (r.get("provenance") or {}).get("index")), None)
    ident = json.dumps({"paper": paper_id, "code": code_sha, "index": (index or {}).get("fingerprint_sha256"),
                        "inputs": sorted((Path(r["file"]).name, r.get("analysed_at")) for r in results)},
                       sort_keys=True)
    run_id = "r_rng_" + hashlib.sha256(ident.encode()).hexdigest()[:16]
    doc = {
        "schema_version": "2.0", "paper_id": paper_id, "run_id": run_id,
        "paper_metadata": findings_v2.paper_metadata_projection(metadata),
        "findings": rows,
        "channels": findings_v2.channels_block(**{CHANNEL: (state, detail)}),
        "adjudication": {"ran": False},
        "provenance": {k: v for k, v in {
            "pipeline_version": f"rngdetect {__version__} (code {code_sha})",
            "analysed_at": analysed_at,
            "analysed_at_source": "recorded" if analysed_at else None,
            "backend": "rngdetect"}.items() if v is not None},
    }
    if metadata.get("title"):
        doc["paper_title"] = metadata["title"]
    meta = {
        "component": PRODUCER, "kind": PRODUCER,
        "analysed_at": analysed_at, "analysed_at_source": "recorded" if analysed_at else None,
        "rngdetect_version": __version__, "code_sha256": code_sha, "index": index,
        "options": next((r.get("options") for r in results if r.get("options")), None),
        "inputs": [{"file": os.path.relpath(r["file"], paper_dir), "sha256": _sha256_file(Path(r["file"])),
                    "analysed_at": r.get("analysed_at"), "seconds": r.get("seconds"),
                    "error": r.get("error"), "n_sequences": r.get("n_sequences"),
                    "n_tested": _tested(r), "sequence_stats": r.get("sequence_stats"),
                    "inventory": r.get("inventory"), "n_hits_all_tiers": len(r.get("hits") or [])}
                   for r in results],
        "n_findings": len(rows), "n_tier3_not_filed": n_tier3,
    }
    return doc, meta


def validate_document(doc: dict) -> None:
    import jsonschema
    findings_v2, prompts = _toolkit()
    jsonschema.validate(doc, prompts.findings_schema_v2())
    problems = findings_v2.validate_producer_constraints(doc["findings"])
    if problems:
        raise ValueError(f"{doc['run_id']}: {problems}")


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def map_results(results: list[dict], project: Path) -> tuple[dict[Path, list[dict]], list[str], list[Path]]:
    """(paper dir -> its results, unmapped files, paper dirs with no result)."""
    from forensic_metascience_ai_toolkit.discovery import iter_paper_dirs
    papers = sorted((p.resolve() for p in iter_paper_dirs(project)), key=lambda p: -len(p.parts))
    by_paper: dict[Path, list[dict]] = defaultdict(list)
    unmapped: list[str] = []
    for r in results:
        f = Path(r["file"]).resolve()
        home = next((p for p in papers if p in f.parents), None)
        if home is None:
            unmapped.append(r["file"])
        else:
            by_paper[home].append(r)
    unscreened = [p for p in papers if p not in by_paper]
    return by_paper, unmapped, unscreened


def known_paper_dirs(corpus: str) -> set[str]:
    """Paper dirs (corpus-relative) the findings database already holds for a corpus."""
    from forensic_metascience_ai_toolkit import db_push
    conn = db_push._connect(None)
    try:
        cur = conn.cursor()
        cur.execute("select p.dir from papers p join corpora c on c.id = p.corpus_id "
                    "where c.name = %s", (corpus,))
        return {row[0] for row in cur.fetchall()}
    finally:
        conn.close()


def export(run_dir: Path, project: Path, *, push: bool = False, dry_run: bool = False,
           only_known_papers: bool = False, log=print) -> dict:
    _toolkit()
    from .summary import load_results
    results = load_results(run_dir)
    by_paper, unmapped, unscreened = map_results(results, project)
    held_back = 0
    if only_known_papers:
        # Adding hundreds of papers that carry only an RNG run to a project is a
        # decision about that project's review list; by default stay inside it.
        known = known_paper_dirs(Path(project).name)
        root = Path(project).resolve()
        keep = {p: r for p, r in by_paper.items() if p.relative_to(root).as_posix() in known}
        held_back = len(by_paper) - len(keep)
        by_paper = keep
    report = {"run_dir": str(run_dir), "project": str(project), "n_results": len(results),
              "n_papers_exported": 0, "n_unmapped_files": len(unmapped), "unmapped_files": unmapped,
              "n_paper_dirs_not_screened": len(unscreened), "channel_states": {},
              "n_findings": 0, "papers_with_findings": [], "pushed": None, "dry_run": dry_run,
              "only_known_papers": only_known_papers, "n_screened_papers_held_back": held_back}
    docs = []
    for paper_dir, res in sorted(by_paper.items()):
        doc, meta = build_document(paper_dir, res)
        validate_document(doc)
        state = doc["channels"][CHANNEL]["state"]
        report["channel_states"][state] = report["channel_states"].get(state, 0) + 1
        report["n_findings"] += len(doc["findings"])
        if doc["findings"]:
            report["papers_with_findings"].append(paper_dir.name)
        if not dry_run:
            out = paper_dir / RUN_DIR_NAME
            out.mkdir(exist_ok=True)
            _write_json(out / "findings.v2.json", doc)
            _write_json(out / "run_meta.json", meta)
        docs.append((paper_dir, doc, meta))
        report["n_papers_exported"] += 1
    if push and not dry_run:
        report["pushed"] = push_docs(docs, log=log)
    _write_json(Path(run_dir).parent / f"{Path(run_dir).name}.workbench_export.json", report)
    return report


def push_docs(docs: list[tuple[Path, dict, dict]], *, log=print, reviews: bool = True) -> dict:
    """Push exactly these runs (not every run of each paper) to the local findings database,
    then each paper's `review.json` verdicts (`db_push.push_reviews`: append-only, run-scoped;
    a bucket naming a run the database does not know is reported as unmatched, never dropped)."""
    from forensic_metascience_ai_toolkit import db_push
    conn = db_push._connect(None)          # refuses any non-local host
    n = 0
    rev = {"pushed": 0, "unchanged": 0, "unmatched": []}
    orphans: dict[str, list[str]] = {}
    try:
        for i, (paper_dir, doc, meta) in enumerate(docs, 1):
            try:
                rec = db_push.push_run(conn, doc, meta, paper_dir, db_push._corpus_of(paper_dir),
                                       run_name=RUN_DIR_NAME)
                if rec.get("review_orphans"):
                    orphans[paper_dir.name] = rec["review_orphans"]
                if reviews and (paper_dir / "review.json").exists():
                    r = db_push.push_reviews(conn, rec["paper_pk"], paper_dir)
                    rev["pushed"] += r["pushed"]
                    rev["unchanged"] += r["unchanged"]
                    rev["unmatched"] += [f"{paper_dir.name}/{u}" for u in r["unmatched"]]
                conn.commit()
                n += 1
            except Exception:
                conn.rollback()
                raise
            if i % 200 == 0 or i == len(docs):
                log(f"  pushed {i}/{len(docs)} runs")
    finally:
        conn.close()
    return {"runs": n, "reviews": rev, "review_orphans": orphans}


# ---------------------------------------------------------------------------- table hits

_TABLE_CTX: dict[str, dict] = {}        # one paper's parsed tables at a time


def _table_context(file: Path) -> dict:
    """The detector's grids (`table_review.table_wraps`, what `hit_cells` indexes) and the
    toolkit's tables (`extract_xml_text_with_tables(tables="full")`, the addressing the
    workbench renders) of one article XML, parsed once per paper."""
    key = str(file)
    ctx = _TABLE_CTX.get(key)
    if ctx is None:
        import xml.etree.ElementTree as ET
        from forensic_metascience_ai_toolkit.extraction.jats import extract_xml_text_with_tables
        from ..sources.jats_tables import _ln
        from .table_review import table_wraps
        root = ET.parse(file).getroot()
        article = root if _ln(root.tag) == "article" else next(
            (el for el in root.iter() if _ln(el.tag) == "article"), root)
        ctx = {"detector": table_wraps(article),
               "toolkit": extract_xml_text_with_tables(file, tables="full").get("tables") or []}
        _TABLE_CTX.clear()
        _TABLE_CTX[key] = ctx
    return ctx


def _toolkit_table(tables: list[dict], table_id: str, label: str) -> dict | None:
    """The toolkit's table for a detector table id (`<wrap id>` + `#k` for the k-th `<table>`
    of one wrap; the toolkit numbers those separately under the same id), else by a unique
    label, else None (the row is then anchored by table only)."""
    base, _, k = (table_id or "").partition("#")
    k = int(k) if k.isdigit() else 0
    if base:
        same = [t for t in tables if (t.get("id") or "") == base]
        if k < len(same):
            return same[k]
    if label:
        same = [t for t in tables if (t.get("label") or "").strip().lower() == label.strip().lower()]
        if len(same) == 1:
            return same[0]
    return None


def _cell_anchors(hit: dict, det: dict | None, tk: dict | None, label: str) -> tuple[list[dict], int, list]:
    """(verified `table_cell` anchors, n unplaced, detector grid cells) for one block.

    The detector's grid row r (0-based, header rows included) is the toolkit's `data` row
    `r - n_header_rows + 1` (the toolkit folds its header rows into `data[0]`), rendered as
    `data-row = r - n_header_rows + 2` with the folded header as row 1; `col` is 0-based in
    both. A cell is anchored only when the toolkit's cell text parses to the observed value
    (`math.isclose`): a header-row disagreement between the two parsers must not place a
    highlight on the wrong row."""
    from .table_review import _cell_value, hit_cells
    cells = (hit_cells(hit, det["cells"], det["header_rows"]) if det
             else [None] * len(hit["observed"]))
    if tk is None or not tk.get("data"):
        return [], len(cells), cells
    data, n_head = tk["data"], int(tk.get("n_header_rows") or 0)
    part = (hit.get("context") or {}).get("part") or "value"
    anchors: list[dict] = []
    unplaced = 0
    for k, rc in enumerate(cells):
        placed = None
        if rc is not None:
            r, c = rc
            row = r - n_head + 2
            if row >= 2 and row - 1 < len(data) and 0 <= c < len(data[row - 1]):
                raw = data[row - 1][c]
                v = _cell_value(raw, part)
                obs = hit["observed"][k]
                if not math.isnan(v) and math.isclose(v, obs, rel_tol=1e-9, abs_tol=1e-12):
                    placed = {"kind": "table_cell", "table": label, "table_num": tk["table_num"],
                              "source": "article", "row": row, "col": c, "raw": raw, "value": obs,
                              "cells": [f"r{row}c{c}"], "role": "said", "part": part}
        if placed is None:
            unplaced += 1
        else:
            anchors.append(placed)
    return anchors, unplaced, cells


def _table_grid(det: dict | None, hit: dict, hit_cells_by_block: dict, placed: int, unplaced: int) -> dict:
    ctx = hit.get("context") or {}
    grid = {"label": (det or {}).get("label") or ctx.get("table_label") or "",
            "caption": (det or {}).get("caption") or ctx.get("caption") or "",
            "foot": (det or {}).get("foot") or "", "header_rows": (det or {}).get("header_rows", 0),
            "cells": None, "hit_cells": hit_cells_by_block, "placed": placed}
    if det:
        cells = det["cells"]
        truncated = len(cells) > GRID_MAX_ROWS or any(len(r) > GRID_MAX_COLS for r in cells)
        clipped = [r[:GRID_MAX_COLS] for r in cells[:GRID_MAX_ROWS]]
        if len(json.dumps(clipped, ensure_ascii=False)) > GRID_MAX_BYTES:
            clipped, truncated = None, True
        grid["cells"] = clipped
        if truncated:
            grid["truncated"] = True
    if unplaced:
        grid["unplaced"] = unplaced
    return grid


def _slug_part(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s or "")).strip("_").lower() or "x"


def _table_row(hits: list[dict], file: Path, version: str, code_sha: str) -> dict:
    """One finding per (table, generator family, seed) of a Europe PMC table hit group."""
    from .replay import replay_script
    blocks = _blocks(hits)
    best = blocks[0]
    ctx = best.get("context") or {}
    gen_base = best["generator"].split(":")[0]
    lang, call = _GEN_PHRASE.get(gen_base, (gen_base, "seed {s}"))
    seed_call = call.format(s=best["seed"])
    n_values = sum(b["n"] for b in blocks)
    tier = min(b["tier"] for b in blocks)
    tctx = _table_context(file)
    det = tctx["detector"].get(ctx.get("table_id"))
    label = (det or {}).get("label") or _table_label(best)
    tk = _toolkit_table(tctx["toolkit"], ctx.get("table_id") or "", label)
    table_num = tk["table_num"] if tk else None
    anchors: list[dict] = []
    placed = unplaced = 0
    hit_cells_by_block: dict[str, list] = {}
    for i, b in enumerate(blocks[:MAX_BLOCKS_LISTED]):
        a, u, cells = _cell_anchors(b, det, tk, label)
        hit_cells_by_block[str(i)] = cells
        placed += len(a)
        unplaced += u
        if i == 0:
            anchors = a[:MAX_CELL_ANCHORS]
    axis_phrase = f"{best['axis']} '{best['family']}'"
    where = f"{label}, {axis_phrase}"
    title = f"{label}: {n_values} values in {axis_phrase} reproduce {lang} {seed_call} draws"
    caption = (ctx.get("caption") or "").strip()
    desc = (f"{where}: {n_values} values in {len(blocks)} block(s) equal, point for point in the "
            f"order the table prints them, an affine image of the draws a {lang} generator emits "
            f"after {seed_call} (largest residual {best['rel_resid']:.1e} of the value range; a chance "
            f"match this close is expected about 10^{best['log10_chance']:.0f} times across the whole "
            f"search). " + (f"Caption: \"{caption[:160]}\". " if caption else "")
            + "An innocent explanation exists when the table reports simulation inputs or a seeded "
            "random procedure (random assignment, a bootstrap, a demo): check the caption and the "
            "methods before reading it as measured data.")
    blocks_listed = [{k: b.get(k) for k in ("tier", "kind", "generator", "seed", "offset", "n",
                                            "obs_start", "obs_end", "axis", "family", "scope",
                                            "role_hint", "rel_resid", "excess_bits", "log10_chance",
                                            "loc", "scale")}
                     | {"column": (b.get("context") or {}).get("col"), "row": (b.get("context") or {}).get("row"),
                        "part": (b.get("context") or {}).get("part")}
                     for b in blocks[:MAX_BLOCKS_LISTED]]
    problem = None
    if not anchors:
        if tk is None:
            problem = ("the toolkit's table parser has no table with this id or label; the finding "
                       "is placed by table caption only")
            anchors = []
        else:
            problem = (f"none of the {unplaced} matched cells parsed to its value at the toolkit's "
                       "address (header-row or span disagreement between the two table parsers); "
                       "anchored by table only")
            anchors = [{"kind": "table_cell", "table": label, "table_num": table_num, "source": "article"}]
    elif unplaced:
        problem = (f"{unplaced} of {placed + unplaced} matched cells did not parse to their value at "
                   "the toolkit's address and are not anchored (see computed.table_grid.unplaced)")
    slug_table = f"t{table_num}" if table_num else f"t_{_slug_part(ctx.get('table_id') or label)}"
    row = {
        "slug": f"rng_{slug_table}_{gen_base}_{best['seed']}",
        "producer": PRODUCER,
        "technique": "no_tool_exists",
        "computed_by": "deterministic_track",
        "title": title,
        "description": desc,
        "location": where,
        "outcome": "problem",
        "provisional_severity": TIER_SEVERITY[tier],
        "severity_is_provisional": True,
        "impossible": False,
        "quarantined": True,
        "quarantine_reason": QUARANTINE_REASON,
        "inputs": {"pmcid": ctx.get("pmcid"), "table": label, "table_id": ctx.get("table_id"),
                   "table_num": table_num, "column": best["family"], "part": ctx.get("part"),
                   "axis": best["axis"], "generator": best["generator"], "seed": best["seed"],
                   "stream_position": best["offset"], "n_values": n_values, "n_blocks": len(blocks),
                   "match_kind": best["kind"], "tier": tier,
                   "excess_bits": round(best["excess_bits"], 1),
                   "log10_chance": round(best["log10_chance"], 1)},
        "reported": {"observed_first_values": [round(v, 6) for v in best["observed"][:SAMPLE_VALUES]],
                     "units": "printed table values"},
        "computed": {"generated_first_values": [round(v, 6) for v in best["generated"][:SAMPLE_VALUES]],
                     "blocks": blocks_listed,
                     "n_blocks_not_listed": max(0, len(blocks) - MAX_BLOCKS_LISTED),
                     "replay": replay_script(blocks),
                     "table_grid": _table_grid(det, best, hit_cells_by_block, placed, unplaced)},
        "anchors": anchors,
        "notes": (f"Found by `rngdetect europepmc` over shard {ctx.get('shard')} (rngdetect {version}, "
                  f"code {code_sha}); the article XML beside this run is the screened source. The replay "
                  "in `computed.replay` regenerates the matched values; `computed.blocks` lists every "
                  "matched block and `computed.table_grid` the table with the hit cells."),
        "reproduction_kind": "no_command_applies",
    }
    if problem:
        row["anchor_problem"] = problem
    return row


# ------------------------------------------------------------------ Europe PMC: paper folders

def _doi_of_article(root) -> str | None:
    from ..sources.jats_tables import _ln
    for el in root.iter():
        name = _ln(el.tag)
        if name == "article-id" and el.get("pub-id-type") == "doi":
            doi = "".join(el.itertext()).strip()
            doi = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", doi, flags=re.I)
            return doi or None
        if name == "body":
            break
    return None


def write_paper_folder(project: Path, pmcid: str, xml: bytes, *, shard: str) -> tuple[Path, dict]:
    """Create `<project>/<slug>/` for one Europe PMC article the toolkit's way: slug is the
    DOI's directory name when the front matter has a DOI, else the lower-cased PMCID; the
    article is `<slug>/<slug>.xml` (what `jats.find_xml` prefers); `metadata.json` comes from
    `paper_metadata.ensure_metadata(network=False)` (reads the XML only; it does not write
    offline, so the record is cached here); `<slug>.provenance.json` names the source.

    Returns (paper_dir, facts about the article used for the run's channel and provenance)."""
    import xml.etree.ElementTree as ET
    from forensic_metascience_ai_toolkit import paper_ids, paper_metadata
    from forensic_metascience_ai_toolkit.extraction.jats import find_xml
    from ..sources.jats_tables import extract_article
    root = ET.fromstring(xml)
    info = extract_article(root, shard)
    doi = _doi_of_article(root)
    slug = paper_ids.doi_dirname(doi) if doi else pmcid.lower()
    paper_dir = Path(project) / slug
    paper_dir.mkdir(parents=True, exist_ok=True)
    xml_path = paper_dir / f"{slug}.xml"
    tmp = xml_path.with_suffix(".xml.tmp")
    tmp.write_bytes(xml)
    tmp.replace(xml_path)
    found = find_xml(paper_dir)
    if found != xml_path:
        raise RuntimeError(f"{paper_dir}: find_xml returned {found}, expected {xml_path}")
    pdf = next((l["href"] for l in info.links if l.get("kind") == "pdf"), None)
    _write_json(paper_dir / f"{slug}.provenance.json",
                {"source": EPMC_SOURCE, "shard": shard, "pmcid": pmcid, "pmcid_ver": info.pmcid_ver,
                 "pdf_href": pdf, "year": info.year})
    meta = paper_metadata.ensure_metadata(paper_dir, network=False)
    if not (paper_dir / "metadata.json").exists():
        # The XML is written as the dump has it (double-encoded characters included); the
        # metadata derived from it is ours to read correctly, so the title and names are
        # repaired the way the detector repairs cell text (`jats_tables.fix_text`).
        paper_metadata._write(paper_dir, _repair_text(meta))
    return paper_dir, {"slug": slug, "xml": xml_path, "doi": doi, "pmcid_ver": info.pmcid_ver,
                       "year": info.year, "n_tables": info.n_tables, "n_sequences": len(info.sequences),
                       "extract_error": info.error}


def _repair_text(obj):
    """`fix_text` over every string in a JSON-like record (lists and dicts recursed)."""
    from ..sources.jats_tables import fix_text
    if isinstance(obj, str):
        return fix_text(obj)
    if isinstance(obj, list):
        return [_repair_text(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _repair_text(v) for k, v in obj.items()}
    return obj


def _read_pmcids(path: Path) -> list[str]:
    from ..corpus.europepmc import _norm_pmcid
    out = []
    for line in Path(path).read_text().splitlines():
        tok = line.strip().split(",")[0].strip()
        if tok and tok.lower() != "pmcid" and not tok.startswith("#"):
            out.append(_norm_pmcid(tok))
    return list(dict.fromkeys(out))


def _shards_of(run_dir: Path, pmcids: set[str]) -> dict[str, str]:
    """pmcid -> shard for requested articles without hits, from the run's per-shard manifests."""
    out: dict[str, str] = {}
    for f in sorted((run_dir / "manifest").glob("*.jsonl")):
        shard = f.name[:-len(".jsonl")]
        with f.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    p = json.loads(line).get("pmcid")
                except ValueError:
                    continue
                if p in pmcids and p not in out:
                    out[p] = shard
        if len(out) == len(pmcids):
            break
    return out


def _extract_task(task) -> dict:
    path, pmcids = task
    try:
        os.nice(10)
    except OSError:
        pass
    from ..corpus.europepmc import extract_articles
    return extract_articles(Path(path), pmcids)


def _extract_all(corpus: Path, by_shard: dict[str, list[str]], jobs: int) -> dict[str, bytes]:
    tasks = [(str(corpus / f"{s}.xml.gz"), sorted(p)) for s, p in sorted(by_shard.items())]
    out: dict[str, bytes] = {}
    if jobs > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(min(jobs, len(tasks))) as pool:
            for res in pool.imap_unordered(_extract_task, tasks):
                out.update(res)
    else:
        for t in tasks:
            out.update(_extract_task(t))
    return out


def _shard_done_time(run_dir: Path, shard: str) -> str | None:
    try:
        t = (run_dir / "tables" / f"{shard}.done").read_text().strip()
        return t or None
    except OSError:
        return None


def export_europepmc(run_dir: Path, project: Path, *, pmcids: Path | None = None,
                     verdicts: Path | None = None, corpus: Path | None = None, jobs: int = 8,
                     push: bool = False, dry_run: bool = False, log=print) -> dict:
    """Paper folders and `forensic_review_rng/` runs for a `rngdetect europepmc` table run.

    Default: every article with a hit. `pmcids` restricts to (or, for articles without hits,
    adds) the listed PMCIDs; an article without hits gets a run whose channel says what was
    searched. `dry_run` builds everything in a scratch folder and writes nothing to `project`."""
    _toolkit()
    from .table_review import load_hits
    run_dir, project = Path(run_dir), Path(project)
    run_info = json.loads((run_dir / "run.json").read_text())
    corpus = Path(corpus or run_info["corpus"])
    hits = load_hits(run_dir)
    by_art: dict[str, list[dict]] = defaultdict(list)
    for h in hits:
        by_art[h["context"]["pmcid"]].append(h)
    shard_of = {p: hs[0]["context"]["shard"] for p, hs in by_art.items()}
    requested = _read_pmcids(pmcids) if pmcids else sorted(by_art)
    want = [p for p in requested]
    missing_shard = [p for p in want if p not in shard_of]
    if missing_shard:
        shard_of.update(_shards_of(run_dir, set(missing_shard)))
    unknown = sorted(p for p in want if p not in shard_of)
    want = [p for p in want if p in shard_of]
    by_shard: dict[str, list[str]] = defaultdict(list)
    for p in want:
        by_shard[shard_of[p]].append(p)
    log(f"{len(hits)} hits in {len(by_art)} articles; exporting {len(want)} article(s) from "
        f"{len(by_shard)} shard(s)" + (f"; {len(unknown)} requested PMCID(s) unknown to the run" if unknown else ""))
    articles = _extract_all(corpus, by_shard, jobs)
    not_in_shard = sorted(p for p in want if p not in articles)
    report = {"run_dir": str(run_dir), "project": str(project), "corpus": str(corpus), "n_hits": len(hits),
              "n_articles_with_hits": len(by_art), "n_requested": len(requested),
              "unknown_pmcids": unknown, "not_found_in_shard": not_in_shard,
              "n_papers_exported": 0, "channel_states": {}, "n_findings": 0,
              "n_cells_placed": 0, "n_cells_unplaced": 0, "n_rows_table_only": 0,
              "n_rows_no_toolkit_table": 0, "papers": [], "verdicts": None, "pushed": None,
              "dry_run": dry_run}
    started = run_info.get("started_at")
    options = {k: run_info.get(k) for k in ("margin_bits", "gpu", "jobs", "index", "n_streams", "corpus")}
    docs: list[tuple[Path, dict, dict]] = []
    by_pmcid: dict[str, tuple[Path, dict]] = {}
    scratch = tempfile.TemporaryDirectory(prefix="rng_epmc_dry_") if dry_run else None
    target = Path(scratch.name) if scratch else project
    try:
        for i, pmcid in enumerate(want, 1):
            xml = articles.get(pmcid)
            if xml is None:
                continue
            shard = shard_of[pmcid]
            paper_dir, facts = write_paper_folder(target, pmcid, xml, shard=shard)
            result = {"file": str(facts["xml"]),
                      "hits": [{**h, "file": str(facts["xml"])} for h in by_art.get(pmcid, [])],
                      "analysed_at": _shard_done_time(run_dir, shard) or started,
                      "sequence_stats": {"jats_table": {"n_ge_8": facts["n_sequences"], "tables": facts["n_tables"]}},
                      "inventory": {"tables": facts["n_tables"]}, "n_sequences": facts["n_sequences"],
                      "provenance": run_info.get("provenance") or {}, "options": options,
                      "error": facts["extract_error"]}
            doc, meta = build_document(paper_dir, [result])
            validate_document(doc)
            meta["source"] = {"kind": EPMC_SOURCE, "shard": shard, "pmcid": pmcid,
                              "pmcid_ver": facts["pmcid_ver"], "doi": facts["doi"]}
            state = doc["channels"][CHANNEL]["state"]
            report["channel_states"][state] = report["channel_states"].get(state, 0) + 1
            placed = unplaced = table_only = no_table = 0
            for row in doc["findings"]:
                g = row["computed"]["table_grid"]
                placed += g.get("placed", 0)
                unplaced += g.get("unplaced", 0)
                if not any("row" in a for a in row["anchors"]):
                    table_only += 1
                    if row["inputs"].get("table_num") is None:
                        no_table += 1
            report["n_findings"] += len(doc["findings"])
            report["n_cells_placed"] += placed
            report["n_cells_unplaced"] += unplaced
            report["n_rows_table_only"] += table_only
            report["n_rows_no_toolkit_table"] += no_table
            report["papers"].append({"pmcid": pmcid, "slug": facts["slug"], "doi": facts["doi"],
                                     "n_findings": len(doc["findings"]), "n_hits": len(by_art.get(pmcid, [])),
                                     "cells_placed": placed, "cells_unplaced": unplaced,
                                     "rows_table_only": table_only, "channel": state})
            out = paper_dir / RUN_DIR_NAME
            out.mkdir(exist_ok=True)
            _write_json(out / "findings.v2.json", doc)
            _write_json(out / "run_meta.json", meta)
            docs.append((paper_dir, doc, meta))
            by_pmcid[pmcid] = (paper_dir, doc)
            report["n_papers_exported"] += 1
            if i % 25 == 0 or i == len(want):
                log(f"  {i}/{len(want)} articles -> {report['n_findings']} findings, "
                    f"{report['n_cells_placed']} cells placed, {report['n_cells_unplaced']} unplaced")
        if verdicts:
            report["verdicts"] = import_verdicts(Path(verdicts), by_pmcid, log=log)
        if push and not dry_run:
            report["pushed"] = push_docs(docs, log=log)
    finally:
        if scratch:
            scratch.cleanup()
    _write_json(run_dir.parent / f"{run_dir.name}.workbench_export.json", report)
    return report


def import_verdicts(csv_path: Path, by_pmcid: dict[str, tuple[Path, dict]], *, log=print) -> dict:
    """The HTML table reviewer's CSV (`pmcid, verdict, category, auto_category, note, reviewer,
    time, title`) as run-scoped reviews: the paper-level verdict goes onto every finding of the
    paper (`verdict_scope: "paper"`, `rng_category`) and onto a `__paper__` entry, the paper is
    marked complete. Each written decision is read back through `merge_review`: an unknown
    decision would be reverted silently there, and this is where that would surface."""
    from forensic_metascience_ai_toolkit.review_io import RNG_DECISIONS, merge_review, write_review
    stats = {"csv": str(csv_path), "n_rows": 0, "n_papers_applied": 0, "n_findings_decided": 0,
             "unmatched_pmcids": [], "unknown_verdicts": [], "decisions": {}}
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        stats["n_rows"] += 1
        pmcid = (r.get("pmcid") or "").strip().upper()
        verdict = (r.get("verdict") or "").strip()
        if not verdict:
            continue
        decision = VERDICT_MAP.get(verdict)
        if decision is None or decision not in RNG_DECISIONS:
            stats["unknown_verdicts"].append(f"{pmcid}:{verdict}")
            continue
        target = by_pmcid.get(pmcid)
        if target is None:
            stats["unmatched_pmcids"].append(pmcid)
            continue
        paper_dir, doc = target
        reviewer = (r.get("reviewer") or "").strip() or "html_table_reviewer"
        at = (r.get("time") or "").strip() or None
        entry = {k: v for k, v in {
            "decision": decision, "reviewer": reviewer, "at": at,
            "note": (r.get("note") or "").strip() or None,
            "verdict_scope": "paper", "rng_category": (r.get("category") or "").strip() or None,
            "rng_verdict": verdict}.items() if v is not None}
        issues = {f["finding_id"]: dict(entry) for f in doc["findings"]}
        issues["__paper__"] = dict(entry)
        merged = write_review(paper_dir, {"run": RUN_DIR_NAME, "run_status": "complete", "issues": issues,
                                          "paper": {"status": "complete", "reviewed_by": reviewer,
                                                    "reviewed_at": at}})
        again = merge_review(json.loads((paper_dir / "review.json").read_text(encoding="utf-8")), {})
        for store in (merged, again):
            bucket = ((store.get("runs") or {}).get(RUN_DIR_NAME) or {}).get("issues") or {}
            for key in issues:
                if (bucket.get(key) or {}).get("decision") != decision:
                    raise RuntimeError(f"{paper_dir.name}: decision {decision!r} for {key} did not round-trip "
                                       f"through merge_review (got {(bucket.get(key) or {}).get('decision')!r})")
        stats["n_papers_applied"] += 1
        stats["n_findings_decided"] += len(doc["findings"])
        stats["decisions"][decision] = stats["decisions"].get(decision, 0) + 1
    log(f"verdicts: {stats['n_papers_applied']} paper(s) from {stats['n_rows']} CSV row(s); "
        f"{len(stats['unmatched_pmcids'])} unmatched, {len(stats['unknown_verdicts'])} unknown verdict(s)")
    return stats
