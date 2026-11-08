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

Needs the toolkit importable (`forensic_metascience_ai_toolkit` >= 1.101.0):
    PYTHONPATH=<toolkit>/src:<this checkout> <toolkit python> -m rngdetect.cli \
        export-workbench RUN_DIR PROJECT_ROOT [--push]
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

RUN_DIR_NAME = "forensic_review_rng"
PRODUCER = "rng_track"
CHANNEL = "rng_track"
TIER_SEVERITY = {1: 3, 2: 2}          # quarantined rows never exceed QUARANTINE_CAP (3)
MAX_BLOCKS_LISTED = 40
SAMPLE_VALUES = 20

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


def _where(hit: dict, file: Path) -> str:
    page = _page_of(hit.get("locator", ""))
    kind = hit.get("source_kind")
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
    return (hit.get("file"), hit.get("locator"), hit.get("generator", "").split(":")[0], hit.get("seed"))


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
        vec = st.get("pdf_vector", {}).get("families", 0) + st.get("svg", {}).get("families", 0)
        img = st.get("pdf_image", {}).get("plausible_families", 0) + st.get("raster", {}).get("plausible_families", 0)
        tab = st.get("tabular", {}).get("n_ge_8", 0)
        parts.append(f"{Path(r['file']).name}: {vec} vector marker families, {img} plausible "
                     f"raster marker families, {tab} numeric columns")
    detail = f"rngdetect {version} screened {n_files} file(s). " + "; ".join(parts)
    if errors:
        detail += f". {len(errors)} file(s) failed: " + "; ".join(
            f"{Path(r['file']).name}: {str(r['error'])[:120]}" for r in errors[:3])
    if n_tier3:
        detail += f". {n_tier3} weak or jitter-axis match(es) not filed as findings (tier 3)"
    if tested == 0:
        return "refused", ("nothing testable: no plotted point clouds or numeric columns the "
                           "detector can search. " + detail)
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


def push_docs(docs: list[tuple[Path, dict, dict]], *, log=print) -> dict:
    """Push exactly these runs (not every run of each paper) to the local findings database."""
    from forensic_metascience_ai_toolkit import db_push
    conn = db_push._connect(None)          # refuses any non-local host
    n = 0
    try:
        for i, (paper_dir, doc, meta) in enumerate(docs, 1):
            try:
                db_push.push_run(conn, doc, meta, paper_dir, db_push._corpus_of(paper_dir),
                                 run_name=RUN_DIR_NAME)
                conn.commit()
                n += 1
            except Exception:
                conn.rollback()
                raise
            if i % 200 == 0 or i == len(docs):
                log(f"  pushed {i}/{len(docs)} runs")
    finally:
        conn.close()
    return {"runs": n}
