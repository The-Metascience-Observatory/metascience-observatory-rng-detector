"""Standalone reviewer for the Europe PMC table screen.

Builds one self-contained HTML page (no network, no external scripts) from a corpus run:
one card per article, each hit table re-extracted in full from its shard with the matching cells
highlighted, observed vs generated values per hit, the replay snippet, and the article context
(citing paragraphs, simulation keywords). Verdicts are kept in the browser (localStorage) and
exported/imported as CSV.

    rngdetect review-tables --run runs/europepmc_tables_v2 \
        --triage runs/europepmc_tables_v2_review.csv --out runs/europepmc_tables_v2_reviewer.html
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..sources.jats_tables import _grid, _header_rows, _ids, _ln, _text, fix_text, parse_cell

TEMPLATE = Path(__file__).with_name("table_review.html")


# ------------------------------------------------------------------ hits

def load_hits(run_dir: Path) -> list[dict]:
    hits = []
    for f in sorted((run_dir / "tables").glob("*.jsonl")):
        for line in f.open():
            if line.strip():
                hits.append(json.loads(line))
    return hits


# ------------------------------------------------------------------ tables from the shards

def table_wraps(article) -> dict[str, dict]:
    """Every <table> of an article keyed as `jats_tables.tables` keys them (wrap id, '#k' suffix),
    with the full caption and the table footnotes."""
    out = {}
    for tw in article.iter():
        if _ln(tw.tag) != "table-wrap":
            continue
        label = caption = ""
        foot = []
        for ch in tw:
            n = _ln(ch.tag)
            if n == "label":
                label = _text(ch)
            elif n == "caption":
                caption = _text(ch)
            elif n == "table-wrap-foot":
                foot.append(_text(ch))
        for k, t in enumerate(el for el in tw.iter() if _ln(el.tag) == "table"):
            cells, n_head = _grid(t)
            if not cells:
                continue
            tid = tw.get("id", "") + (f"#{k}" if k else "")
            out[tid] = {"label": label, "caption": caption, "foot": " ".join(foot),
                        "cells": cells, "header_rows": _header_rows(cells, n_head)}
    return out


def _cell_value(cell: str, part: str) -> float:
    v, _, v2, _ = parse_cell(cell)
    return v2 if part == "second" else v


def hit_cells(hit: dict, cells: list[list[str]], header_rows: int) -> list[list[int] | None]:
    """Grid (row, col), 0-based, of each observed value of a hit, or None where it can't be placed.

    Column hits carry the 1-based grid rows of their sequence (`context.rows`); row hits are the
    numeric cells of one grid row in column order, as `grid_sequences` builds them."""
    ctx = hit["context"]
    part = ctx.get("part") or "value"
    if hit["axis"] == "column" and ctx.get("rows"):
        j = ctx["col"] - 1
        seq_cells = [(r - 1, j) for r in ctx["rows"]]
    elif hit["axis"] == "row" and ctx.get("row"):
        i = ctx["row"] - 1
        row = cells[i] if i < len(cells) else []
        seq_cells = [(i, j) for j, c in enumerate(row) if not math.isnan(parse_cell(c)[0])]
    else:
        return [None] * len(hit["observed"])
    out = []
    for k in range(len(hit["observed"])):
        idx = hit["obs_start"] + k
        out.append(list(seq_cells[idx]) if idx < len(seq_cells) else None)
    return out


def _extract_shard(task) -> dict:
    """{pmcid: {table_id: table}} for the wanted articles of one shard."""
    path, wanted = task
    try:
        os.nice(10)
    except OSError:
        pass
    from ..corpus.europepmc import _iter_articles
    want = {p: set(t) for p, t in wanted.items()}
    found: dict = {}
    for art in _iter_articles(Path(path)):
        pmcid, _, _ = _ids(art)
        if pmcid not in want:
            continue
        tw = table_wraps(art)
        found[pmcid] = {tid: tw[tid] for tid in want[pmcid] if tid in tw}
        if len(found) == len(want):
            break
    return found


# ------------------------------------------------------------------ building the page

def _decimals(x: float) -> int:
    s = repr(float(x))
    if "e" in s or "." not in s:
        return 0
    return min(len(s.split(".")[1].rstrip("0")), 8)


def _hit_view(h: dict, cells_of: list | None) -> dict:
    obs = np.asarray(h["observed"], dtype=float)
    gen = np.asarray(h["generated"], dtype=float)
    half = 0.5 * 10.0 ** -max((_decimals(v) for v in obs), default=0)
    clipped = set((h.get("extra") or {}).get("clipped_indices") or [])
    off = [bool(abs(o - g) > 1.5 * half) for o, g in zip(obs, gen)]
    gname = h["generator"].split(":")
    return {
        "generator": h["generator"], "family_name": gname[0], "dist": gname[1] if len(gname) > 1 else "",
        "seed": h["seed"], "offset": h["offset"], "n": h["n"], "bits": round(h["excess_bits"], 1),
        "log10_chance": round(h["log10_chance"], 1), "r": h["r"], "max_resid": h["max_abs_resid"],
        "tier": h["tier"], "axis": h["axis"], "part": h["context"].get("part"),
        "column": h["family"], "table_id": h["context"].get("table_id"),
        "snippet": h["snippet"], "a": h["a"], "b": h["b"],
        "observed": h["observed"], "generated": [round(g, 10) for g in h["generated"]],
        "clipped": sorted(clipped), "off": off, "cells": cells_of,
    }


def build(run_dir: Path, triage_csv: Path | None, context_json: Path | None, corpus: Path,
          jobs: int = 8) -> dict:
    hits = load_hits(run_dir)
    by_art: dict[str, list] = defaultdict(list)
    for h in hits:
        by_art[h["context"]["pmcid"]].append(h)

    # which tables to pull from which shard
    wanted: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for p, hs in by_art.items():
        for h in hs:
            wanted[h["context"]["shard"]][p].add(h["context"]["table_id"])
    tasks = [(str(corpus / f"{s}.xml.gz"), {p: sorted(t) for p, t in arts.items()})
             for s, arts in wanted.items()]
    tables: dict[str, dict] = {}
    if jobs > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(min(jobs, len(tasks))) as pool:
            for res in pool.imap_unordered(_extract_shard, tasks):
                tables.update(res)
    else:
        for t in tasks:
            tables.update(_extract_shard(t))

    triage = {}
    if triage_csv and triage_csv.exists():
        for r in csv.DictReader(triage_csv.open()):
            triage[r["pmcid"]] = r
    ctx = json.loads(context_json.read_text()) if context_json and context_json.exists() else {}

    articles, placed, total = [], 0, 0
    for p, hs in by_art.items():
        tri, c = triage.get(p, {}), ctx.get(p, {})
        tabs = tables.get(p, {})
        tlist, hviews = [], []
        for tid in dict.fromkeys(h["context"]["table_id"] for h in sorted(hs, key=lambda h: h["locator"])):
            t = tabs.get(tid)
            th = [h for h in hs if h["context"]["table_id"] == tid]
            th.sort(key=lambda h: (h["axis"], h["context"].get("col") or 0, h["context"].get("row") or 0))
            hidx = []
            for h in th:
                cells_of = hit_cells(h, t["cells"], t["header_rows"]) if t else None
                if cells_of:
                    for k, rc in enumerate(cells_of):
                        total += 1
                        if rc and rc[0] < len(t["cells"]) and rc[1] < len(t["cells"][rc[0]]):
                            v = _cell_value(t["cells"][rc[0]][rc[1]], h["context"].get("part") or "value")
                            if not math.isnan(v) and math.isclose(v, h["observed"][k], rel_tol=1e-9, abs_tol=1e-12):
                                placed += 1
                hidx.append(len(hviews))
                hviews.append(_hit_view(h, cells_of))
            tlist.append({"table_id": tid, "label": (t or {}).get("label") or th[0]["context"].get("table_label"),
                          "caption": (t or {}).get("caption") or th[0]["context"].get("caption"),
                          "foot": (t or {}).get("foot", ""), "cells": (t or {}).get("cells"),
                          "header_rows": (t or {}).get("header_rows", 0), "hits": hidx})
        seeds = sorted({f'{v["family_name"]} {v["seed"]}' for v in hviews})
        articles.append({
            "pmcid": p, "shard": hs[0]["context"]["shard"],
            "title": fix_text(c.get("title") or tri.get("title", "")),
            "journal": fix_text(c.get("journal") or tri.get("journal", "")),
            "year": c.get("year") or tri.get("year", ""),
            "category": (tri.get("category") or "?")[:1], "category_label": tri.get("category", ""),
            "auto_note": tri.get("note", ""),
            "total_bits": round(sum(h["excess_bits"] for h in hs)), "n_hits": len(hs), "seeds": seeds,
            "table_refs": [fix_text(s) for s in c.get("table_refs", [])],
            "keyword_sentences": [fix_text(s) for s in c.get("keyword_sentences", [])],
            "tables": tlist, "hits": hviews,
        })
    order = {"C": 0, "B": 1, "A": 2}
    articles.sort(key=lambda a: (order.get(a["category"], 3), -a["total_bits"]))
    return {"run": str(run_dir), "n_hits": len(hits), "n_articles": len(articles),
            "cells_total": total, "cells_placed": placed, "articles": articles}


def write_html(data: dict, out: Path) -> None:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", payload)
    out.write_text(html)
