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
- a per-file screening run (`rngdetect screen`: one JSON per PDF or spreadsheet
  inside an existing project's paper folders), rows anchored by `page_bbox`;
- a Europe PMC table run (`rngdetect europepmc`, `--europepmc`): the articles with hits have
  no paper folder yet, so each one is created from its shard (`<slug>/<slug>.xml`, the
  toolkit's `metadata.json`, a provenance sidecar) and its rows are anchored by `table_cell`
  in the toolkit's own addressing, each cell verified by value against the toolkit's table
  parser before it is written (`computed.table_grid.unplaced` counts the ones that were not).
  The HTML table reviewer's verdict CSV (`--verdicts`) becomes run-scoped reviews. Spreadsheet,
  file-set and PDF runs (`--pmc-sheets`, `--file-runs`, `--pmc-pdfs`) add their hits to the same papers.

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

import numpy as np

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
    "matlab_v5": ("MATLAB (legacy v5 generator)", "rand/randn('state',{s})"),
    "matlab_v4": ("MATLAB (legacy v4 generator)", "rand/randn('seed',{s})"),
    "stata_mt64": ("Stata", "set seed {s}"),
    "stata_kiss32": ("Stata (13 or earlier)", "set seed {s}"),
    "vba_randomize": ("VBA (Excel macro)", "Rnd -1: Randomize {s}"),
    "vba_randomize_fresh": ("VBA (Excel macro)", "Randomize {s} in a fresh session"),
    "vba_rnd_neg": ("VBA (Excel macro)", "Rnd(-{s})"),
    "vba_fresh": ("VBA (Excel macro)", "start-up with no Randomize"),
    "atp_win": ("Excel for Windows (Analysis ToolPak)", "Random Number Generation with Random Seed {s}"),
    "atp_mac": ("Excel for Mac (Analysis ToolPak)", "Random Number Generation with Random Seed {s}"),
    "spss_mc": ("SPSS", "SET SEED {s}"),
    "spss_mt": ("SPSS (Mersenne Twister)", "SET MTINDEX {s}"),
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


def _pdf_table_cells_bbox(hit: dict, file: Path, page: int) -> list[float] | None:
    """Extent (PDF points) of the matched values of a PDF table column. Corpus hits keep no word
    positions, only the column's label (`p6 col@x347 y111`), so the column is read again from
    the saved PDF with the same extractor and the label picks it; the matched values are its
    `obs_start:obs_end` (or `member_indices`). None when the label is not found again or the
    re-read values differ from the hit's."""
    try:
        import pymupdf as fitz
        from ..sources.fulltext_tables import pdf_numeric_columns
        doc = fitz.open(str(file))
        if not 1 <= page <= len(doc):
            return None
        seqs = pdf_numeric_columns(doc[page - 1], str(file))
    except Exception:  # noqa: BLE001 -- no box is not an error: the anchor falls back to the page
        return None
    for sq in seqs:
        if sq.provenance.family != hit.get("family"):
            continue
        boxes = sq.provenance.extra.get("boxes") or []
        idx = hit.get("member_indices") or list(range(int(hit.get("obs_start") or 0),
                                                      int(hit.get("obs_end") or len(boxes))))
        if not idx or max(idx) >= len(boxes) or len(boxes) != len(sq.values):
            return None
        obs = hit.get("observed") or []
        if hit.get("kind") == "ordered" and obs and len(obs) == len(idx) and not all(
                abs(float(sq.values[i]) - float(o)) <= 1e-9 + 1e-9 * abs(float(o)) for i, o in zip(idx, obs)):
            return None
        sel = [boxes[i] for i in idx]
        return [min(b[0] for b in sel), min(b[1] for b in sel), max(b[2] for b in sel), max(b[3] for b in sel)]
    return None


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
    if page is None:
        return None, "no page or extent was recorded for this match"
    if kind == "pdf_table" and file.suffix.lower() == ".pdf":
        bbox = _pdf_table_cells_bbox(hit, file, page) or bbox
    if not bbox:
        # The page is known: jump there, with no box drawn.
        return {"kind": "page_bbox", "file": file.name, "page": page}, \
            "the page is known but not the extent of the matched values"
    pad = 3.0
    if kind in ("pdf_vector", "pdf_table"):
        x0, y0, x1, y1 = bbox
        return {"kind": "page_bbox", "file": file.name, "page": page,
                "bbox": [round(x0 - pad, 2), round(y0 - pad, 2), round(x1 + pad, 2), round(y1 + pad, 2)]}, None
    if kind == "pdf_image":
        try:
            import pymupdf as fitz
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


def _figure_anchors(blocks: list[dict], file: Path) -> tuple[list[dict], str | None]:
    """(anchors, anchor_problem) of a figure or PDF-table finding: the best block's anchor, and for
    a PDF table, which often has several matched columns, a box for each other block too. The
    first anchor is the one the finding id hashes (by page only, never the box)."""
    anchor, problem = _page_bbox_anchor(blocks[0], file)
    anchors = [anchor] if anchor else []
    if blocks[0].get("source_kind") == "pdf_table" and anchor and anchor.get("bbox"):
        for b in blocks[1:]:
            a, _ = _page_bbox_anchor(b, file)
            if a and a.get("bbox") and a not in anchors:
                anchors.append(a)
    return anchors, problem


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
    if hits[0].get("source_kind") == "tabular":
        return _sheet_row(hits, file, version, code_sha)
    return _figure_row(hits, file, version, code_sha)


# ---------------------------------------------------------------------------- spreadsheet hits

SUPPLEMENT_DIR = "supplementary"
MAX_SHEET_ANCHORS = 40


def _col_letters(c: int) -> str:
    s = ""
    c += 1
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


def _a1(row: int, col: int) -> str:
    return f"{_col_letters(col)}{row + 1}"


def _ranges(cells: list[tuple[int, int]]) -> list[str]:
    """A1 strings for (row, col) cells, runs of adjacent cells in one column or row merged."""
    def step(a, b):
        if a[1] == b[1] and b[0] == a[0] + 1:
            return "down"
        if a[0] == b[0] and b[1] == a[1] + 1:
            return "right"
        return None

    out, i = [], 0
    while i < len(cells):
        j = i
        d = step(cells[i], cells[i + 1]) if i + 1 < len(cells) else None
        while d and j + 1 < len(cells) and step(cells[j], cells[j + 1]) == d:
            j += 1
        a, b = _a1(*cells[i]), _a1(*cells[j])
        out.append(a if i == j else f"{a}:{b}")
        i = j + 1
    return out


def _sheet_cells_label(hit: dict) -> str | None:
    """'col N' / 'row N' of the matched sequence (corpus hits keep it in context, file screens in extra)."""
    for d in (hit.get("context") or {}, hit.get("extra") or {}):
        c = d.get("cells")
        if isinstance(c, str) and c.split()[:1] in (["col"], ["row"]):
            return c
    return None


def _sheet_name(hit: dict) -> str | None:
    """The worksheet name exactly as the workbook spells it (names can end in a space)."""
    ctx = hit.get("context") or {}
    if isinstance(ctx.get("sheet"), str) and ctx["sheet"]:
        return ctx["sheet"]
    s = (hit.get("locator") or "").removeprefix("sheet ")
    return s if s.strip() else None


_RAW_SHEETS: dict[tuple, dict] = {}


def _raw_sheet(path: Path, sheet: str | None) -> dict | None:
    """{(row, col): value} straight from the file, 0-based with A1 at (0, 0): the check that a
    frame position really is the cell it names (pandas readers can drop leading empty rows)."""
    key = (str(path), sheet)
    if key in _RAW_SHEETS:
        return _RAW_SHEETS[key]
    from ..sources.tabular import _resolve, _sniff
    out: dict | None = None
    try:
        path = _resolve(Path(path))
        kind = _sniff(path)
        if kind == "xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb[sheet] if sheet in wb.sheetnames else (wb.worksheets[0] if len(wb.sheetnames) == 1 else None)
            if ws is not None:
                out = {}
                for r, row in enumerate(ws.iter_rows(values_only=True)):
                    for c, v in enumerate(row):
                        if v is not None:
                            out[(r, c)] = v
            wb.close()
        elif kind == "xls":
            import xlrd
            book = xlrd.open_workbook(str(path), on_demand=True)
            names = book.sheet_names()
            sh = book.sheet_by_name(sheet) if sheet in names else (book.sheet_by_index(0) if len(names) == 1 else None)
            if sh is not None:
                out = {(r, c): sh.cell_value(r, c) for r in range(sh.nrows) for c in range(sh.ncols)
                       if sh.cell_value(r, c) != ""}
        elif kind == "text":
            from ..sources.tabular import _read_text
            df = next(iter(_read_text(path, None).values()), None)       # its row i is line i + 1
            if df is not None:
                out = {(r, c): v for (r, c), v in np.ndenumerate(df.to_numpy(dtype=object)) if v is not None}
    except Exception:  # noqa: BLE001
        out = None
    _RAW_SHEETS.clear()
    _RAW_SHEETS[key] = out
    return out


def _sheet_block_cells(hit: dict, path: Path) -> tuple[list[tuple[int, int]], bool]:
    """(cells of the matched values, exact). Exact when every cell, read straight from the file,
    holds the value the detector matched; otherwise the cells are the frame positions only."""
    from ..sources.tabular import sequence_cells
    label = _sheet_cells_label(hit)
    if not label:
        return [], False
    try:
        cells = sequence_cells(path, _sheet_name(hit), label)
    except Exception:  # noqa: BLE001
        return [], False
    obs = hit.get("observed") or []
    s0, s1 = int(hit.get("obs_start") or 0), int(hit.get("obs_end") or len(obs))
    picked = cells[s0:s1]
    if not picked:
        return [], False
    exact = len(obs) == len(picked) and all(abs(v - o) <= 1e-9 * max(1.0, abs(o)) for (_, _, v), o in zip(picked, obs))
    from ..sources.column_pairs import is_pair
    if is_pair(label):                       # the values are differences or ratios, not what the cells hold
        return [(r, c) for r, c, _ in picked], exact
    raw = _raw_sheet(path, _sheet_name(hit)) if exact else None
    if raw is not None:
        from ..sources.tabular import _cell_float
        for r, c, v in picked:
            got = _cell_float(raw.get((r, c)))
            if not (np.isfinite(got) and abs(got - v) <= 1e-9 * max(1.0, abs(v))):
                got = _cell_float(raw.get((r, c)), dec_comma=True)       # `1,234` in a decimal-comma column
            if not (np.isfinite(got) and abs(got - v) <= 1e-9 * max(1.0, abs(v))):
                exact = False
                break
    else:
        exact = False
    return [(r, c) for r, c, _ in picked], exact


def _sheet_row(hits: list[dict], file: Path, version: str, code_sha: str) -> dict:
    """A spreadsheet finding: the figure-style row, plus the matched cells of every block as
    `table_cell` anchors {file (paper-relative), sheet, cells, label, approximate}."""
    row = _figure_row(hits, file, version, code_sha)
    blocks = _blocks(hits)
    sheet = _sheet_name(blocks[0])
    labels = list(dict.fromkeys(str(b.get("family") or "column") for b in blocks))
    if len(labels) > 1:                      # one seed across several columns: name them all
        one = f"{blocks[0].get('axis')} '{labels[0]}'"
        shown = ", ".join(f"'{l}'" for l in labels[:4]) + (f" and {len(labels) - 4} more" if len(labels) > 4 else "")
        many = f"{blocks[0].get('axis')}s {shown}"
        for k in ("title", "description", "location"):
            row[k] = row[k].replace(one, many, 1)
    try:
        rel = file.relative_to(file.parent.parent).as_posix() if file.parent.name == SUPPLEMENT_DIR else file.name
    except ValueError:
        rel = file.name
    anchors, all_exact, first_cells = [], True, None
    for b in blocks[:MAX_SHEET_ANCHORS]:
        cells, exact = _sheet_block_cells(b, file)
        if not cells:
            all_exact = False
            continue
        rng = _ranges(cells)
        a = {"kind": "table_cell", "file": rel, "cells": rng, "label": str(b.get("family") or "column")[:120],
             "approximate": not exact}
        if sheet:
            a["sheet"] = sheet
        anchors.append(a)
        all_exact &= exact
        if first_cells is None:
            first_cells = rng
    if anchors:
        row["anchors"] = anchors
        row.pop("anchor_problem", None)
        where = row["location"]
        span = first_cells[0] if len(first_cells) == 1 else f"{first_cells[0]} … {first_cells[-1]}"
        row["location"] = f"{where}, cells {span}" + ("" if all_exact else " (approximate)")
        row["inputs"].update({"sheet": sheet, "column": blocks[0].get("family"), "cells": first_cells[:20],
                              "cells_exact": all_exact})
    else:
        row["anchor_problem"] = "the matched cells could not be located in the file again"
        row["inputs"].update({"sheet": sheet, "column": blocks[0].get("family")})
    parts = ["rng_s", _slug_part(Path(file).stem)[:24]] + ([_slug_part(sheet)[:16]] if sheet else []) + \
        [row["inputs"]["generator"].split(":")[0], str(row["inputs"]["seed"])]
    row["slug"] = "_".join(parts)
    row["notes"] += (f" Matched cells are listed per block in `anchors` (file {rel}"
                     + (f", sheet '{sheet}'" if sheet else "") + ").")
    return row


def _figure_row(hits: list[dict], file: Path, version: str, code_sha: str) -> dict:
    from .replay import replay_script
    blocks = _blocks(hits)
    best = blocks[0]
    gen_base = best["generator"].split(":")[0]
    lang, call = _GEN_PHRASE.get(gen_base, (gen_base, "seed {s}"))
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
    anchors, problem = _figure_anchors(blocks, file)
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
        "anchors": anchors,
        "notes": (f"Reproduce with: rngdetect screen '{file.name}' (rngdetect {version}, "
                  f"code {code_sha}). `computed.replay` outlines the generating "
                  "calls (the replay kit regenerates the values exactly); `computed.blocks` lists every "
                  "matched block."),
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
            n += int(d.get("plausible_families") or 0)
        else:
            n += int(d.get("n_ge_8") or 0)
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
        if set(st) == {"tabular"}:
            parts.append(f"{Path(r['file']).name}: {st['tabular'].get('n_ge_8', 0)} numeric column(s)/row(s) searched")
            continue
        vec = st.get("pdf_vector", {}).get("families", 0) + st.get("svg", {}).get("families", 0)
        img = st.get("pdf_image", {}).get("plausible_families", 0) + st.get("raster", {}).get("plausible_families", 0)
        tab = st.get("tabular", {}).get("n_ge_8", 0)
        parts.append(f"{Path(r['file']).name}: {vec} vector marker families, {img} plausible "
                     f"raster marker families, {tab} numeric columns")
    n_xml = sum("jats_table" in (r.get("sequence_stats") or {}) for r in results if not r.get("error"))
    if n_xml:
        what = "the article XML" + (f" and {n_files - n_xml} supplementary spreadsheet(s)" if n_files > n_xml else "")
    else:
        what = f"{n_files} file(s)"
    detail = f"rngdetect {version} screened {what}. " + "; ".join(parts)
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
        "tools": screening_tools(results),
    }
    return doc, meta


def screening_tools(results: list[dict]) -> list[dict]:
    """`tool-stamp/1` of the code that SCREENED these files (each result's `provenance.tool`),
    not of the exporter. Files screened by different code give one entry each; results from
    before the stamp give the version they recorded and nothing else."""
    out, seen = [], set()
    for r in results:
        p = r.get("provenance") or {}
        t = p.get("tool") or {"schema": "tool-stamp/1", "tool": "rngdetect",
                              "version": p.get("rngdetect_version"), "git_commit": None,
                              "git_dirty": "unknown", "code_sha256": None}
        key = (t.get("version"), t.get("git_commit"), t.get("code_sha256"))
        if key not in seen:
            seen.add(key)
            out.append({"role": "detector", **t})
    return out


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
           only_known_papers: bool = False, only_with_findings: bool = False, log=print) -> dict:
    """`only_with_findings`: papers whose screen found nothing get no run folder and no database
    row; they are only counted in the report."""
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
              "only_known_papers": only_known_papers, "n_screened_papers_held_back": held_back,
              "only_with_findings": only_with_findings, "n_papers_without_findings_not_written": 0}
    docs = []
    for paper_dir, res in sorted(by_paper.items()):
        doc, meta = build_document(paper_dir, res)
        if doc["findings"] and not dry_run:
            from .replay_kit import write_kit
            write_kit(paper_dir, res, doc)
        validate_document(doc)
        state = doc["channels"][CHANNEL]["state"]
        report["channel_states"][state] = report["channel_states"].get(state, 0) + 1
        report["n_findings"] += len(doc["findings"])
        if doc["findings"]:
            report["papers_with_findings"].append(paper_dir.name)
        elif only_with_findings:
            report["n_papers_without_findings_not_written"] += 1
            continue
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


def push_docs(docs: list[tuple[Path, dict, dict]], *, log=print, reviews: bool = True,
              corpus: str | None = None) -> dict:
    """Push exactly these runs (not every run of each paper) to the local findings database,
    then each paper's `review.json` verdicts (`db_push.push_reviews`: append-only, run-scoped;
    a bucket naming a run the database does not know is reported as unmatched, never dropped).
    `corpus` names the corpus for every paper; without it the toolkit derives it from each paper's
    parent folder, which is wrong for a paper moved into a group folder (`likely_innocent/<slug>`)."""
    from forensic_metascience_ai_toolkit import db_push
    conn = db_push._connect(None)          # refuses any non-local host
    n = 0
    rev = {"pushed": 0, "unchanged": 0, "unmatched": []}
    orphans: dict[str, list[str]] = {}
    try:
        for i, (paper_dir, doc, meta) in enumerate(docs, 1):
            try:
                rec = db_push.push_run(conn, doc, meta, paper_dir, corpus or db_push._corpus_of(paper_dir),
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
                  f"code {code_sha}); the article XML beside this run is the screened source. "
                  "`computed.replay` outlines the generating calls (the replay kit regenerates the values "
                  "exactly); `computed.blocks` lists every matched block and `computed.table_grid` the table with the hit cells."),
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


def find_paper_dir(project: Path, slug: str) -> Path:
    """Where paper `slug` lives in `project`: `<project>/<slug>` (or the folder a symlink there points
    to), else an existing `<project>/<group>/<slug>` one level down (papers moved into a group such as
    `likely_innocent/`), else `<project>/<slug>` for a new paper. So a re-export never recreates a
    moved paper at the top level."""
    top = Path(project) / slug
    if top.exists():
        return top.resolve() if top.is_symlink() else top
    groups = Path(project).iterdir() if Path(project).is_dir() else ()
    for group in sorted(p for p in groups if p.is_dir() and not p.name.startswith(".")):
        cand = group / slug
        if cand.is_dir() and not cand.is_symlink():
            return cand
    return top


def write_paper_folder(project: Path, pmcid: str, xml: bytes, *, shard: str,
                       source: str | None = None) -> tuple[Path, dict]:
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
    paper_dir = find_paper_dir(Path(project), slug)
    paper_dir.mkdir(parents=True, exist_ok=True)
    xml_path = paper_dir / f"{slug}.xml"
    tmp = xml_path.with_suffix(".xml.tmp")
    # The Europe PMC dump is double-encoded ("Â°" for "°"); the reviewer reads this file, so
    # it is written repaired, the same way the detector repairs cell text (`fix_text`).
    from ..sources.jats_tables import fix_text
    tmp.write_bytes(fix_text(xml.decode("utf-8")).encode("utf-8"))
    tmp.replace(xml_path)
    found = find_xml(paper_dir)
    if found != xml_path:
        raise RuntimeError(f"{paper_dir}: find_xml returned {found}, expected {xml_path}")
    pdf = next((l["href"] for l in info.links if l.get("kind") == "pdf"), None)
    _write_json(paper_dir / f"{slug}.provenance.json",
                {"source": source or EPMC_SOURCE, "shard": shard, "pmcid": pmcid, "pmcid_ver": info.pmcid_ver,
                 "pdf_href": pdf, "year": info.year})
    meta = paper_metadata.ensure_metadata(paper_dir, network=False)
    if not (paper_dir / "metadata.json").exists():
        # Repaired again in case the metadata reader takes text from elsewhere in the record.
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


def _pmc_key(p: str | None) -> str:
    """PMCID without its version ('PMC123.2' -> 'PMC123'): runs differ in which form they record."""
    return str(p or "").strip().upper().split(".")[0]


def _load_sheet_hits(run_dirs: list[Path], subdir: str = "sheets", min_tier_hit: bool = False) -> dict[str, list[dict]]:
    """pmcid -> hits of `rngdetect pmc-sheets` runs (`subdir` 'sheets'), file sets ('files') or PMC PDF
    runs ('pdfs'), each hit with its run dir, duplicates across runs dropped. `min_tier_hit`: keep only
    articles with at least one tier 1-2 hit that is not plot jitter (the ones that make findings)."""
    out: dict[str, list[dict]] = defaultdict(list)
    seen = set()
    for rd in run_dirs:
        for f in sorted((rd / subdir).glob("*.jsonl")):
            for line in f.open():
                if not line.strip():
                    continue
                h = json.loads(line)
                ctx = h.get("context") or {}
                key = (h["file"], h.get("locator"), ctx.get("cells"), h["generator"], h["seed"], h["offset"],
                       h.get("obs_start"), h.get("n"))
                if key in seen:
                    continue
                seen.add(key)
                h["_run_dir"] = str(rd)
                h["_subdir"] = subdir
                out[_pmc_key(ctx.get("pmcid") or ctx.get("paper"))].append(h)
    if min_tier_hit:
        out = {p: hs for p, hs in out.items()
               if any(h["tier"] <= 2 and h.get("role_hint") != "jitter" for h in hs)}
    return dict(out)


def _sheet_results(paper_dir: Path, hits: list[dict]) -> list[dict]:
    """One screening result per hit spreadsheet, the file copied into `<paper>/supplementary/`."""
    import shutil
    from ..corpus.pmc_sheets import MAX_ROWS, extract_isolated
    by_file: dict[str, list[dict]] = defaultdict(list)
    for h in hits:
        by_file[h["file"]].append(h)
    out = []
    for src, hs in sorted(by_file.items()):
        src_p = Path(src)
        dst = paper_dir / SUPPLEMENT_DIR / src_p.name
        dst.parent.mkdir(exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src_p.stat().st_size:
            shutil.copy2(src_p, dst)
        from ..corpus.fileset import _extract as any_file     # .mat, .Rdata, .sav ... (archive file sets)
        seqs, err = extract_isolated(dst, MAX_ROWS, 120,
                                     extract_fn=any_file if hs[0].get("_subdir") == "files" else None)
        rd = Path(hs[0]["_run_dir"])
        run_info = json.loads((rd / "run.json").read_text())
        done = None
        try:
            done = (rd / hs[0].get("_subdir", "sheets") / f"{hs[0]['context']['shard']}.done").read_text().strip() or None
        except OSError:
            pass
        out.append({"file": str(dst),
                    "hits": [{k: v for k, v in h.items() if k not in ("_run_dir", "_subdir")} | {"file": str(dst)} for h in hs],
                    "analysed_at": done or run_info.get("started_at"),
                    "sequence_stats": {"tabular": {"n_ge_8": len(seqs)}}, "n_sequences": len(seqs),
                    "provenance": run_info.get("provenance") or {},
                    "options": {k: run_info.get(k) for k in ("margin_bits", "gpu", "index", "n_streams", "max_rows")},
                    "error": err, "source": {"mirror_file": src}})
    return out


BUCKET_SHARD = "pmc-oa-opendata"
BUCKET_SOURCE = "pmc_oa_opendata"


def _bucket_xml(pmcid_ver: str) -> bytes:
    """Article XML from the PMC open-access bucket, MD5-checked (`corpus/pmc_pdfs`)."""
    import hashlib
    from ..corpus import pmc_pdfs
    meta = pmc_pdfs._metadata(pmcid_ver, pmc_pdfs.MIRROR)
    if not meta.get("xml_url"):
        raise LookupError("open-access record without XML")
    url, md5 = pmc_pdfs._s3_to_https(meta["xml_url"])
    data = pmc_pdfs._get_retry(url, 120)
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise ValueError("XML MD5 mismatch")
    return data


def _pdf_results(paper_dir: Path, slug: str, hits: list[dict], log=print) -> list[dict]:
    """One screening result per screened PDF (`rngdetect pmc-pdfs`), the PDF saved permanently in the
    paper folder as `<slug>.pdf` with `<slug>.pdf_source.json` (scripts/fetch_pmc_pdfs.py's format).
    An existing different PDF of the paper is left alone; the screened one is then `<slug>.pmc_oa.pdf`."""
    import hashlib
    import shutil
    from datetime import datetime, timezone
    from ..corpus import pmc_pdfs
    if not hits:
        return []
    ctx = hits[0].get("context") or {}
    rd = Path(hits[0]["_run_dir"])
    pid, url, md5 = ctx.get("pmcid"), ctx.get("file"), ctx.get("pdf_md5")
    src = rd / pmc_pdfs.HIT_PDFS / f"{pid}.pdf"
    if not src.exists() or (md5 and hashlib.md5(src.read_bytes()).hexdigest() != md5):
        src.parent.mkdir(parents=True, exist_ok=True)
        data = pmc_pdfs._get_retry(url, 300)
        if md5 and hashlib.md5(data).hexdigest() != md5:
            raise ValueError(f"{pid}: the PDF at {url} no longer has the screened MD5")
        tmp = src.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(src)
    dst = paper_dir / f"{slug}.pdf"
    if dst.exists() and hashlib.md5(dst.read_bytes()).hexdigest() != md5:
        dst = paper_dir / f"{slug}.pmc_oa.pdf"
    if not dst.exists():
        tmp = dst.with_suffix(".pdf.part")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
    _write_json(dst.with_suffix(".pdf_source.json") if dst.name == f"{slug}.pdf" else
                paper_dir / f"{slug}.pmc_oa.pdf_source.json",
                {"source": BUCKET_SOURCE, "pmcid": pid, "url": url, "md5": md5, "bytes": dst.stat().st_size,
                 "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "screened_by": "rngdetect pmc-pdfs", "run": str(rd)})
    run_info = json.loads((rd / "run.json").read_text())
    done = None
    try:
        done = (rd / "pdfs" / f"{ctx.get('shard')}.done").read_text().strip() or None
    except OSError:
        pass
    n_seqs = None
    try:
        st = json.loads((rd / "pdfs" / f"{ctx.get('shard')}.stats.json").read_text())
        n_seqs = next((a.get("sequences") for a in st.get("per_article", []) if a.get("pmcid") == pid), None)
    except (OSError, ValueError):
        pass
    return [{"file": str(dst),
             "hits": [{k: v for k, v in h.items() if k not in ("_run_dir", "_subdir")} | {"file": str(dst)}
                      for h in hits],
             "analysed_at": done or run_info.get("started_at"),
             "sequence_stats": {"pdf_vector": {"n_ge_8": n_seqs}}, "n_sequences": n_seqs,
             "provenance": run_info.get("provenance") or {},
             "options": {k: run_info.get(k) for k in ("margin_bits", "gpu", "index", "n_streams")},
             "error": None, "source": {"url": url, "md5": md5}}]


def _read_triage(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["pmcid"]: r for r in csv.DictReader(f) if r.get("pmcid")}


def _add_triage_note(doc: dict, rec: dict) -> None:
    cat = (rec.get("triage") or "").strip()
    note = (rec.get("note") or "").strip()
    text = (f"Preliminary triage by Claude from the XML-table screen, not a review decision: {cat}"
            + (f" ({note})" if note else "") + ".")
    for row in doc["findings"]:
        if "table_grid" in row.get("computed", {}):
            row["notes"] = text + " " + row["notes"]


def export_europepmc(run_dir: Path, project: Path, *, pmcids: Path | None = None,
                     verdicts: Path | None = None, corpus: Path | None = None, jobs: int = 8,
                     push: bool = False, dry_run: bool = False, sheet_runs: list[Path] | None = None,
                     triage: Path | None = None, report_path: Path | None = None, log=print,
                     replay_kits: bool = True, check_kits: bool = True,
                     pdf_runs: list[Path] | None = None, file_runs: list[Path] | None = None,
                     table_hits: bool = True) -> dict:
    """Paper folders and `forensic_review_rng/` runs for a `rngdetect europepmc` table run.

    Default: every article with a hit. `pmcids` restricts to (or, for articles without hits,
    adds) the listed PMCIDs; an article without hits gets a run whose channel says what was
    searched. `dry_run` builds everything in a scratch folder and writes nothing to `project`.

    `sheet_runs`: `rngdetect pmc-sheets` runs whose hits join the same papers. Each hit spreadsheet
    is copied (read only from the mirror) to `<paper>/supplementary/` and becomes one more input
    of the paper's single rng run, its rows anchored by the matched cells. Articles with sheet hits
    and no table hit are found through `run_dir`'s manifests and created the same way.
    `triage`: the table review CSV (triage, pmcid, note); each paper's triage verdict is added to its
    rows' notes as a preliminary triage, never as a review decision.
    `pdf_runs`: `rngdetect pmc-pdfs` runs. Each article with a tier 1-2 (non-jitter) PDF hit gets its
    screened PDF saved permanently as `<paper>/<slug>.pdf` (from `<run>/hit_pdfs/`, else fetched again
    by URL and MD5) and figure findings anchored by page and box. `file_runs`: `rngdetect fileset`
    runs over the archive members (same handling as sheet runs: files copied to `supplementary/`).
    Articles not in the table corpus get their XML from the PMC open-access bucket.
    `table_hits=False`: leave `run_dir`'s own table hits out (it is then only the article source), e.g.
    for the separate PDF project `rng_europepmc_screen_pdfs`.
    `report_path`: where the export report goes (default `<run_dir>.workbench_export.json`).
    `replay_kits`: write `forensic_review_rng/replay/` (standalone replay code for every finding,
    `replay_kit.write_kit`); `check_kits` runs it and records the result in each finding."""
    _toolkit()
    from .table_review import load_hits
    run_dir, project = Path(run_dir), Path(project)
    run_info = json.loads((run_dir / "run.json").read_text())
    corpus = Path(corpus or run_info["corpus"])
    hits = load_hits(run_dir) if table_hits else []
    by_art: dict[str, list[dict]] = defaultdict(list)
    for h in hits:
        by_art[h["context"]["pmcid"]].append(h)
    shard_of = {p: hs[0]["context"]["shard"] for p, hs in by_art.items()}
    sheet_hits = _load_sheet_hits([Path(r) for r in sheet_runs or []])
    for p, hs in _load_sheet_hits([Path(r) for r in file_runs or []], "files", min_tier_hit=True).items():
        sheet_hits.setdefault(p, []).extend(hs)
    pdf_hits = _load_sheet_hits([Path(r) for r in pdf_runs or []], "pdfs", min_tier_hit=True)
    triage_of = _read_triage(Path(triage)) if triage else {}
    requested = (_read_pmcids(pmcids) if pmcids
                 else sorted(set(by_art) | set(sheet_hits) | set(pdf_hits)))
    want = [p for p in requested]
    missing_shard = [p for p in want if p not in shard_of]
    if missing_shard:
        shard_of.update(_shards_of(run_dir, set(missing_shard)))
    # not in the table corpus: the article XML comes from the PMC open-access bucket
    ver_of = {p: (hs[0].get("context") or {}).get("pmcid") or (hs[0].get("context") or {}).get("paper")
              for p, hs in list(sheet_hits.items()) + list(pdf_hits.items())}
    from_bucket = sorted(p for p in want if p not in shard_of and p in ver_of)
    for p in from_bucket:
        shard_of[p] = BUCKET_SHARD
    unknown = sorted(p for p in want if p not in shard_of)
    want = [p for p in want if p in shard_of]
    by_shard: dict[str, list[str]] = defaultdict(list)
    for p in want:
        by_shard[shard_of[p]].append(p)
    log(f"{len(hits)} hits in {len(by_art)} articles; exporting {len(want)} article(s) from "
        f"{len(by_shard)} shard(s)" + (f"; {len(unknown)} requested PMCID(s) unknown to the run" if unknown else ""))
    articles = _extract_all(corpus, {k: v for k, v in by_shard.items() if k != BUCKET_SHARD}, jobs)
    for p in by_shard.get(BUCKET_SHARD, []):
        try:
            articles[p] = _bucket_xml(ver_of[p])
        except Exception as e:  # noqa: BLE001  network or no XML: reported as not found
            log(f"  {p}: no article XML from the bucket ({type(e).__name__}: {e})")
    not_in_shard = sorted(p for p in want if p not in articles)
    report = {"run_dir": str(run_dir), "project": str(project), "corpus": str(corpus), "n_hits": len(hits),
              "n_articles_with_hits": len(by_art), "n_requested": len(requested),
              "unknown_pmcids": unknown, "not_found_in_shard": not_in_shard,
              "n_papers_exported": 0, "channel_states": {}, "n_findings": 0,
              "n_cells_placed": 0, "n_cells_unplaced": 0, "n_rows_table_only": 0,
              "n_rows_no_toolkit_table": 0, "papers": [], "verdicts": None, "pushed": None,
              "dry_run": dry_run, "sheet_runs": [str(r) for r in sheet_runs or []],
              "n_sheet_articles": len(sheet_hits), "n_sheet_hits": sum(len(v) for v in sheet_hits.values()),
              "n_sheet_files": 0, "n_sheet_findings": 0, "n_sheet_findings_cells_exact": 0,
              "n_triage_notes": 0, "replay_kits": {},
              "pdf_runs": [str(r) for r in pdf_runs or []], "file_runs": [str(r) for r in file_runs or []],
              "n_pdf_articles": len(pdf_hits), "n_pdf_findings": 0, "n_from_bucket": len(from_bucket)}
    started = run_info.get("started_at")
    from .replay_kit import write_kit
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
            paper_dir, facts = write_paper_folder(target, pmcid, xml, shard=shard,
                                                  source=BUCKET_SOURCE if shard == BUCKET_SHARD else None)
            result = {"file": str(facts["xml"]),
                      "hits": [{**h, "file": str(facts["xml"])} for h in by_art.get(pmcid, [])],
                      "analysed_at": _shard_done_time(run_dir, shard) or started,
                      "sequence_stats": {"jats_table": {"n_ge_8": facts["n_sequences"], "tables": facts["n_tables"]}},
                      "inventory": {"tables": facts["n_tables"]}, "n_sequences": facts["n_sequences"],
                      "provenance": run_info.get("provenance") or {}, "options": options,
                      "error": facts["extract_error"]}
            sheet_res = _sheet_results(paper_dir, sheet_hits.get(pmcid, []))
            results = [result] + sheet_res + _pdf_results(paper_dir, facts["slug"], pdf_hits.get(pmcid, []), log=log)
            report["n_sheet_files"] += len(sheet_res)
            doc, meta = build_document(paper_dir, results)
            if pmcid in triage_of:
                _add_triage_note(doc, triage_of[pmcid])
                report["n_triage_notes"] += 1
            if doc["findings"] and replay_kits:
                kit = write_kit(paper_dir, results, doc, check=check_kits)
                report["replay_kits"][kit.get("all_reproduced")] = report["replay_kits"].get(kit.get("all_reproduced"), 0) + 1
            validate_document(doc)
            meta["source"] = {"kind": EPMC_SOURCE, "shard": shard, "pmcid": pmcid,
                              "pmcid_ver": facts["pmcid_ver"], "doi": facts["doi"]}
            state = doc["channels"][CHANNEL]["state"]
            report["channel_states"][state] = report["channel_states"].get(state, 0) + 1
            placed = unplaced = table_only = no_table = 0
            for row in doc["findings"]:
                if row["inputs"].get("page") is not None and "table_grid" not in row["computed"]:
                    report["n_pdf_findings"] += 1
                    continue
                if "table_grid" not in row["computed"]:
                    report["n_sheet_findings"] += 1
                    report["n_sheet_findings_cells_exact"] += bool(row["inputs"].get("cells_exact"))
                    continue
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
                                     "n_sheet_hits": len(sheet_hits.get(pmcid, [])),
                                     "n_pdf_hits": len(pdf_hits.get(pmcid, [])),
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
            # the project's name, also for papers find_paper_dir located in a group folder or behind a symlink
            report["pushed"] = push_docs(docs, log=log, corpus=Path(project).resolve().name)
    finally:
        if scratch:
            scratch.cleanup()
    _write_json(Path(report_path) if report_path else run_dir.parent / f"{run_dir.name}.workbench_export.json", report)
    return report


def import_verdicts(csv_path: Path, by_pmcid: dict[str, tuple[Path, dict]], *, log=print) -> dict:
    """The HTML table reviewer's CSV (`pmcid, verdict, triage, auto_triage, note, reviewer,
    time, title`) as run-scoped reviews: the paper-level verdict goes onto every finding of the
    paper (`verdict_scope: "paper"`, `rng_triage`) and onto a `__paper__` entry, the paper is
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
            "verdict_scope": "paper", "rng_triage": (r.get("triage") or "").strip() or None,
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


def fill_replay_kits(project: Path, run_dir: Path, *, sheet_runs: list[Path] | None = None,
                     only: list[str] | None = None, check: bool = True, log=print) -> dict:
    """Write the replay kit of every existing Europe PMC paper folder in `project` and add it to
    the folder's `findings.v2.json`, without re-exporting the paper. The hits come from the same
    runs the export used (`run_dir` and `sheet_runs`); a paper whose findings no longer line up
    with its hits (the runs changed since the export) is reported and left alone.
    `only`: folder names or PMCIDs to restrict to."""
    from .replay_kit import write_kit
    from .table_review import load_hits
    project = Path(project)
    by_art: dict[str, list[dict]] = defaultdict(list)
    for h in load_hits(Path(run_dir)):
        by_art[h["context"]["pmcid"]].append(h)
    sheet_hits = _load_sheet_hits([Path(r) for r in sheet_runs or []])
    report = {"n_papers": 0, "n_kits": 0, "all_reproduced": 0, "not_all_reproduced": [], "skipped": []}
    # paper folders at the top level and one level down (papers moved into a group such as likely_innocent/)
    tops = [p for p in sorted(project.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    cands = tops + [q for g in tops if not (g / RUN_DIR_NAME).exists() and not g.is_symlink()
                    for q in sorted(g.iterdir()) if q.is_dir()]
    for paper_dir in (p for p in cands if (p / RUN_DIR_NAME / "findings.v2.json").exists()):
        try:
            meta = json.loads((paper_dir / RUN_DIR_NAME / "run_meta.json").read_text())
        except (OSError, ValueError):
            continue
        pmcid = (meta.get("source") or {}).get("pmcid")
        if only and paper_dir.name not in only and pmcid not in only:
            continue
        report["n_papers"] += 1
        doc = json.loads((paper_dir / RUN_DIR_NAME / "findings.v2.json").read_text())
        if not doc.get("findings"):
            continue
        xml = paper_dir / f"{paper_dir.name}.xml"
        results = [{"file": str(xml), "hits": [{**h, "file": str(xml)} for h in by_art.get(pmcid, [])]}]
        files: dict[str, list[dict]] = defaultdict(list)
        for h in sheet_hits.get(pmcid, []):
            files[Path(h["file"]).name].append({k: v for k, v in h.items() if k != "_run_dir"})
        for name, hs in files.items():
            dst = paper_dir / SUPPLEMENT_DIR / name
            results.append({"file": str(dst), "hits": [{**h, "file": str(dst)} for h in hs]})
        kit = write_kit(paper_dir, results, doc, check=check)
        if kit.get("error"):
            report["skipped"].append({"paper": paper_dir.name, "pmcid": pmcid, "why": kit["error"]})
            log(f"  skip {paper_dir.name}: {kit['error']}")
            continue
        validate_document(doc)
        _write_json(paper_dir / RUN_DIR_NAME / "findings.v2.json", doc)
        report["n_kits"] += 1
        if kit.get("all_reproduced"):
            report["all_reproduced"] += 1
        else:
            report["not_all_reproduced"].append({"paper": paper_dir.name, "pmcid": pmcid,
                                                 "python": (kit.get("python") or {}).get("summary"),
                                                 "r": (kit.get("r") or {}).get("summary"),
                                                 "octave": (kit.get("octave") or {}).get("summary"),
                                                 "translation_ok": kit.get("translation_ok"),
                                                 "not_replayable": kit.get("n_blocks_not_replayable")})
        if report["n_kits"] % 20 == 0:
            log(f"  {report['n_kits']} kits written, {report['all_reproduced']} fully reproduced")
    return report
