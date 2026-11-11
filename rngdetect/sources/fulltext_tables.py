"""Tables from a paper's own full text: JATS or Elsevier XML, publisher HTML, and PDF pages.

All three routes end in `jats_tables.grid_sequences`, so cell parsing (leading number, `±`,
CI, `%`, unicode minus, thousands separators, double-encoding repair), precision and the
column/row rules are the same as in the Europe PMC corpus screen.

- XML: every JATS `<table-wrap>`, plus any `<table>` outside one (Elsevier `ce:table` with
  CALS `tgroup/row/entry`, which `jats_tables._grid` already reads).
- HTML: every `<table>`; caption from `<caption>` or the nearest preceding heading-like text.
- PDF: numeric columns rebuilt from the page's words (`pdf_numeric_columns`). PyMuPDF's
  `find_tables` was tried first and dropped: its "lines" strategy needs ruled tables (most
  journal tables have only three horizontal rules) and its "text" strategy turned whole pages,
  two-column body text included, into one grid with words split mid-token.
"""

from __future__ import annotations

from pathlib import Path

import re

import numpy as np

from .jats_tables import Grid, _grid, _ln, _seq, _text, fix_text, grid_sequences, parse_cell
from .model import Sequence

MAX_PDF_PAGES = 60
#: a word is a table number only if it is all number: `12.3`, `−0.85`, `1,234`, `45%`
_NUM_WORD = re.compile(r"^[(\[]?[−‒–—\-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:[.,]\d+)?%?[)\]]?[*†‡a-c]?$")
ALIGN_PT = 2.5          # numbers whose centres (or right edges) agree this closely share a column
MAX_ROW_GAP = 2.6       # a column run breaks at a vertical gap above this many median line pitches


def _with_kind(seqs: list[Sequence], kind: str) -> list[Sequence]:
    for s in seqs:
        s.provenance.source_kind = kind
    return seqs


def grids_from_tree(root) -> list[Grid]:
    """Every table in an XML/HTML tree as a Grid (spans expanded)."""
    out: list[Grid] = []
    for tw in root.iter():
        if _ln(tw.tag) != "table-wrap":
            continue
        label = caption = ""
        for ch in tw:
            n = _ln(ch.tag)
            if n == "label":
                label = _text(ch)
            elif n == "caption":
                caption = _text(ch)[:300]
        for k, t in enumerate(el for el in tw.iter() if _ln(el.tag) == "table"):
            cells, n_head = _grid(t)
            if cells:
                out.append(Grid(cells, n_head, label, (tw.get("id") or "") + (f"#{k}" if k else ""), caption))
    k = 0
    for t in root.iter():
        if _ln(t.tag) != "table":
            continue
        # Tables inside a table-wrap were read above; of nested tables only the outermost is read (its
        # grid already includes the inner text). Decided by ancestry, not by id(): lxml creates element
        # proxies on demand, so ids are reused and a set of ids skipped or repeated tables at random.
        if any(_ln(a.tag) in ("table-wrap", "table") for a in t.iterancestors()):
            continue
        label = caption = ""
        for ch in t:
            n = _ln(ch.tag)
            if n == "label":
                label = _text(ch)
            elif n == "caption":
                caption = _text(ch)[:300]
        cells, n_head = _grid(t)
        if cells:
            k += 1
            out.append(Grid(cells, n_head, label or f"table {k}", t.get("id") or f"table{k}", caption))
    return out


def extract_xml(path: str | Path) -> list[Sequence]:
    from lxml import etree
    parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False, no_network=True)
    try:
        root = etree.parse(str(path), parser).getroot()
    except (etree.XMLSyntaxError, OSError):
        return []
    if root is None:
        return []
    out: list[Sequence] = []
    for g in grids_from_tree(root):
        out.extend(grid_sequences(g, str(path), {"table_id": g.table_id}))
    return _with_kind(out, "xml_table")


def extract_html(path: str | Path) -> list[Sequence]:
    from lxml import html as lhtml
    try:
        root = lhtml.parse(str(path)).getroot()
    except (OSError, ValueError):
        return []
    if root is None:
        return []
    out: list[Sequence] = []
    for g in grids_from_tree(root):
        out.extend(grid_sequences(g, str(path), {"table_id": g.table_id}))
    return _with_kind(out, "html_table")


def _runs(idx: np.ndarray, ys: np.ndarray) -> list[np.ndarray]:
    """Split one aligned column (indices sorted by y) at large vertical gaps."""
    if len(idx) < 2:
        return [idx]
    gaps = np.diff(ys[idx])
    pitch = float(np.median(gaps[gaps > 0.5])) if np.any(gaps > 0.5) else 0.0
    if pitch <= 0:
        return [idx]
    cuts = np.nonzero((gaps > MAX_ROW_GAP * pitch) | (gaps > 40.0))[0]
    return [r for r in np.split(idx, cuts + 1) if len(r)]


def pdf_numeric_columns(page, path: str, min_points: int = 8) -> list[Sequence]:
    """Vertically aligned runs of numbers on one PDF page, top to bottom, as ordered sequences."""
    words = page.get_text("words")
    pts = []
    for w in words:
        t = fix_text(w[4]).strip()
        if not _NUM_WORD.match(t):
            continue
        v, d, _, _ = parse_cell(t.strip("()[]*†‡abc"))
        if np.isnan(v):
            continue
        pts.append((0.5 * (w[0] + w[2]), w[2], 0.5 * (w[1] + w[3]), v, d, t))
    if len(pts) < min_points:
        return []
    P = np.array([(p[0], p[1], p[2]) for p in pts])
    seen: set[tuple] = set()
    out: list[Sequence] = []
    pno = page.number + 1
    for key, label in ((0, "centre"), (1, "right")):
        order = np.argsort(P[:, key])
        groups, cur = [], [order[0]]
        for i in order[1:]:
            if P[i, key] - np.mean(P[cur, key]) <= ALIGN_PT:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)
        for g in groups:
            if len(g) < min_points:
                continue
            idx = np.array(sorted(g, key=lambda i: P[i, 2]))
            # one number per text line: keep the first word when two share a baseline
            keep = [idx[0]] + [b for a, b in zip(idx, idx[1:]) if abs(P[b, 2] - P[a, 2]) > 1.0]
            for run in _runs(np.array(keep), P[:, 2]):
                if len(run) < min_points:
                    continue
                sig = tuple(sorted(int(i) for i in run))
                if sig in seen:
                    continue
                seen.add(sig)
                x = float(np.median(P[run, 0]))
                y0 = float(P[run, 2].min())
                extra = {"page": pno, "x": round(x, 1), "y0": round(y0, 1), "aligned_by": label,
                         "tokens": [pts[i][5] for i in run][:60]}
                sq = _seq([pts[i][3] for i in run], [pts[i][4] for i in run], "column", path,
                          f"page {pno}", f"p{pno} col@x{x:.0f} y{y0:.0f}", extra)
                if sq is not None:
                    out.append(sq)
    return out


def pdf_table_grids(page) -> list[Grid]:
    """Text tables on one PDF page (PyMuPDF `find_tables`)."""
    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001 -- table detection must never sink the page
        return []
    out = []
    for k, t in enumerate(getattr(found, "tables", []) or [], 1):
        try:
            rows = t.extract()
        except Exception:  # noqa: BLE001
            continue
        cells = [[fix_text(" ".join(str(c).split())) if c is not None else "" for c in r] for r in rows]
        if not cells or len(cells) < 2:
            continue
        width = max(len(r) for r in cells)
        cells = [r + [""] * (width - len(r)) for r in cells]
        out.append(Grid(cells, 0, f"page {page.number + 1} table {k}", f"p{page.number + 1}t{k}", ""))
    return out


def extract_pdf_tables(doc, path: str, max_pages: int = MAX_PDF_PAGES) -> list[Sequence]:
    out: list[Sequence] = []
    for pno in range(min(len(doc), max_pages)):
        try:
            out.extend(pdf_numeric_columns(doc[pno], path))
        except Exception:  # noqa: BLE001 -- one odd page must not sink the file
            continue
    return _with_kind(out, "pdf_table")
