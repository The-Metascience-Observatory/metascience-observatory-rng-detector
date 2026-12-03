"""Plotted numbers written in LaTeX source: the exact values an author's figure draws.

Read from the text of one `.tex` (or `.tikz`, `.pgf`) file, with no TeX run:
- `coordinates {(x,y) (x,y) ...}` lists: pgfplots `\\addplot coordinates` and TikZ `plot coordinates`.
  Error offsets (`+- (ex,ey)`) are their own sequences.
- inline data tables: `\\addplot table {<rows>}` and `\\pgfplotstableread{<rows>}\\macro` (tikzplotlib and
  matplotlib2tikz write plots this way). A table given as a file name (`table {data.dat}`) is not read
  here: the file is in the source package and the corpus runner reads it as a data file; its name is
  returned so the runner can record it.
- gnuplot's `tikz` terminal: `\\gppoint{gp mark N}{(x,y)}`, one family per mark type.
- TikZ markers drawn one by one: `(x,y) circle`, one family per `tikzpicture`.

Each list gives an x and a y sequence (and z) in drawing order, as source kind `tex_plot`, with the
printed decimals as precision and the other axis kept in `other_axis` for the post-match jitter test.
Monotone sequences (grid x values) and constant ones are dropped.
"""

from __future__ import annotations

import re

import numpy as np

from .. import config
from .jats_tables import parse_cell
from .model import Provenance, Sequence
from .tex_tables import _group, _skip_ws, strip_comments

MAX_FILE_CHARS = 20_000_000
MAX_POINTS = 200_000
_COORDS = re.compile(r"\bcoordinates\s*\{")
_TABLE = re.compile(r"\\addplot3?\+?\s*(?:\[[^\]]*\]\s*)?(?:[^;]{0,300}?)\btable\s*(\[)?")
_TABLEREAD = re.compile(r"\\pgfplotstableread\s*(\[)?")
_GPPOINT = re.compile(r"\\gppoint\s*\{\s*gp mark\s*(\d+)\s*\}\s*\{\s*\(([^()]*)\)\s*\}")
_TIKZ = re.compile(r"\\begin\s*\{tikzpicture\}(.*?)\\end\s*\{tikzpicture\}", re.S)
_CIRCLE = re.compile(r"\(\s*([-+.\deE]+)\s*,\s*([-+.\deE]+)\s*\)\s*circle\b")
_TUPLE = re.compile(r"(\+-|\+=|-=)?\s*\(([^()]*)\)")
_LEGEND = re.compile(r"\\addlegendentry\s*\{([^{}]{0,80})\}")


def _num(tok: str) -> tuple[float, int]:
    v, d, _, _ = parse_cell(tok.strip())
    return v, d


def _monotone(v: np.ndarray) -> bool:
    d = np.diff(v)
    return bool(np.all(d >= 0) or np.all(d <= 0))


def _seq(vals: list[float], decs: list[int], axis: str, file: str, locator: str, family: str, extra: dict,
         other: np.ndarray | None) -> Sequence | None:
    v = np.asarray(vals, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < config.MIN_POINTS or not ok.all():
        return None
    if np.ptp(v) <= 0 or _monotone(v):
        return None
    ex = dict(extra)
    if other is not None and len(other) == len(v) and np.all(np.isfinite(other)):
        ex["other_axis"] = [float(x) for x in other]
    prec = 0.5 * 10.0 ** (-max(decs))
    return Sequence(v, True, Provenance("tex_plot", file, locator, family[:120], axis, "family", None, ex), prec, "data")


def _points_sequences(pts: list[list[tuple[float, int]]], file: str, locator: str, family: str,
                      extra: dict) -> list[Sequence]:
    """x/y(/z) sequences from a list of points (each a list of (value, decimals))."""
    if len(pts) < config.MIN_POINTS:
        return []
    width = min(len(p) for p in pts)
    out = []
    cols = [np.array([p[k][0] for p in pts]) for k in range(width)]
    for k in range(min(width, 3)):
        axis = "xyz"[k]
        other = cols[1 - k] if width >= 2 and k < 2 else None
        s = _seq(list(cols[k]), [p[k][1] for p in pts], axis, file, locator, f"{family} {axis}", extra, other)
        if s is not None:
            out.append(s)
    return out


def _coordinates(body: str) -> tuple[list, list]:
    """(points, error offsets) of a `coordinates {...}` body."""
    pts, errs = [], []
    for m in _TUPLE.finditer(body):
        parts = [_num(t) for t in m.group(2).split(",")]
        if len(parts) < 2:
            continue
        (errs if m.group(1) else pts).append(parts)
        if len(pts) > MAX_POINTS:
            break
    return pts, errs


def _table_rows(body: str, opts: str) -> list[list[str]]:
    """Rows of an inline pgfplots table as token lists."""
    sep = None
    m = re.search(r"col sep\s*=\s*(comma|semicolon|tab|space|ampersand|colon)", opts)
    if m:
        sep = {"comma": ",", "semicolon": ";", "tab": "\t", "ampersand": "&", "colon": ":"}.get(m.group(1))
    if "row sep" in opts and "\\\\" in body:
        lines = re.split(r"\\\\", body)
    else:
        lines = body.split("\n")
    rows = []
    for ln in lines:
        ln = ln.strip().rstrip("\\").strip()
        if not ln:
            continue
        toks = [t for t in (ln.split(sep) if sep else ln.split())]
        rows.append([t.strip() for t in toks if t.strip()])
        if len(rows) > MAX_POINTS:
            break
    return rows


def _table_sequences(rows: list[list[str]], file: str, locator: str, family: str, extra: dict) -> list[Sequence]:
    if not rows:
        return []
    header = None
    if rows and all(np.isnan(_num(t)[0]) for t in rows[0]):
        header, rows = rows[0], rows[1:]
    if len(rows) < config.MIN_POINTS:
        return []
    width = max(len(r) for r in rows)
    parsed = [[_num(t) for t in r] + [(np.nan, 0)] * (width - len(r)) for r in rows]
    out = []
    cols = [np.array([r[k][0] for r in parsed]) for k in range(width)]
    for k in range(width):
        name = header[k] if header and k < len(header) else f"col {k + 1}"
        other = cols[1] if k == 0 and width > 1 else cols[0] if k > 0 else None
        s = _seq(list(cols[k]), [r[k][1] for r in parsed], "column", file, locator, f"{family} {name}",
                 {**extra, "col": k + 1}, other)
        if s is not None:
            out.append(s)
    return out


def _looks_like_file(body: str) -> bool:
    b = body.strip()
    return bool(b) and "\n" not in b and len(b) < 300 and not re.search(r"\d\s+[-+\d.]", b)


def extract_text(text: str, file: str, base_extra: dict | None = None) -> tuple[list[Sequence], dict]:
    """(sequences, info) of one file's text. info: {'coordinate_lists', 'inline_tables', 'gnuplot_marks',
    'tikz_markers', 'table_files': [names of data files a plot reads]}."""
    text = strip_comments(text[:MAX_FILE_CHARS])
    base = dict(base_extra or {})
    seqs: list[Sequence] = []
    info = {"coordinate_lists": 0, "inline_tables": 0, "gnuplot_marks": 0, "tikz_markers": 0, "table_files": []}

    def line_of(pos: int) -> int:
        return text.count("\n", 0, pos) + 1

    def legend_after(pos: int) -> str:
        m = _LEGEND.search(text, pos, pos + 2000)
        return m.group(1).strip() if m else ""

    for k, m in enumerate(_COORDS.finditer(text)):
        j = m.end() - 1
        g = _group(text, j)
        if g < 0:
            continue
        info["coordinate_lists"] += 1
        pts, errs = _coordinates(text[j + 1:g - 1])
        ln = line_of(m.start())
        loc = f"coordinates line {ln}"
        fam = legend_after(g) or f"plot {k + 1}"
        ex = {**base, "line": ln, "plot_kind": "coordinates"}
        seqs += _points_sequences(pts, file, loc, fam, ex)
        if errs:
            seqs += _points_sequences(errs, file, loc, fam + " error", {**ex, "part": "error"})

    def inline_table(m: re.Match, kind: str, k: int):
        j = m.end()
        opts = ""
        if m.group(1):                                  # options in [...]
            g = _group(text, j - 1, "[", "]")
            if g < 0:
                return
            opts = text[j:g - 1]
            j = _skip_ws(text, g)
        j = _skip_ws(text, j)
        if j >= len(text) or text[j] != "{":
            return
        g = _group(text, j)
        if g < 0:
            return
        body = text[j + 1:g - 1]
        if _looks_like_file(body):
            info["table_files"].append(body.strip())
            return
        info["inline_tables"] += 1
        ln = line_of(m.start())
        fam = legend_after(g) or f"{kind} {k + 1}"
        seqs.extend(_table_sequences(_table_rows(body, opts), file, f"table line {ln}", fam,
                                     {**base, "line": ln, "plot_kind": kind}))

    for k, m in enumerate(_TABLE.finditer(text)):
        inline_table(m, "addplot table", k)
    for k, m in enumerate(_TABLEREAD.finditer(text)):
        inline_table(m, "pgfplotstableread", k)

    marks: dict[str, list] = {}
    for m in _GPPOINT.finditer(text):
        parts = [_num(t) for t in m.group(2).split(",")]
        if len(parts) >= 2:
            marks.setdefault(m.group(1), []).append(parts)
    for mark, pts in marks.items():
        info["gnuplot_marks"] += len(pts)
        seqs += _points_sequences(pts, file, f"gnuplot mark {mark}", f"gp mark {mark}",
                                  {**base, "plot_kind": "gnuplot tikz"})

    for k, m in enumerate(_TIKZ.finditer(text)):
        pts = [[_num(a), _num(b)] for a, b in _CIRCLE.findall(m.group(1))]
        if len(pts) >= config.MIN_POINTS:
            info["tikz_markers"] += len(pts)
            ln = line_of(m.start())
            seqs += _points_sequences(pts, file, f"tikzpicture line {ln}", f"tikz circles {k + 1}",
                                      {**base, "line": ln, "plot_kind": "tikz circles"})
    return seqs, info
