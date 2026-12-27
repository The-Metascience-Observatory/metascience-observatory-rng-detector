"""Numeric columns (and rows of wide tables) from the tables of a LaTeX source file.

Works on the text of one `.tex` file, with no TeX run: each `tabular`-like environment is split into
rows (`\\\\`) and cells (`&`), brace groups are respected, and the cells are turned into plain text
(`$0.12 \\pm 0.03$` -> `0.12 ± 0.03`, `\\num{1.5e-3}` -> `1.5e-3`, `3.4\\times10^{-5}` -> `3.4 × 10^-5`) that
the JATS table reader's cell parser reads (`jats_tables.parse_cell`: leading number, printed decimals,
a second number after `±` or `(`). Column and row sequences then come from `jats_tables.grid_sequences`
with source kind `tex_table`.

Files are read one by one, without following `\\input`: every `.tex` file of a source package is passed
in, so a table kept in its own file is read there. Macros the author defined are not expanded; a cell
that is only a macro reads as text, not a number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .. import config
from .jats_tables import Grid, _header_rows, grid_sequences, parse_cell
from .model import Provenance, Sequence

ENVS = ("tabular", "tabular*", "tabularx", "tabulary", "tabu", "longtable", "longtable*", "supertabular",
        "xtabular", "mpsupertabular", "array", "NiceTabular", "tblr", "longtblr")
# environment -> number of mandatory arguments before the body (the column spec, plus a width first)
_N_ARGS = {"tabular*": 2, "tabularx": 2, "tabulary": 2, "xtabular": 1, "tblr": 1, "longtblr": 1}
_BEGIN = re.compile(r"\\begin\s*\{(" + "|".join(re.escape(e) for e in ENVS) + r")\}")
_FLOAT = re.compile(r"\\begin\s*\{(table\*?|sidewaystable\*?|wraptable|longtable\*?)\}")
MAX_TABLE_CHARS = 400_000         # one environment; beyond this it is not a hand-made table
MAX_FILE_CHARS = 5_000_000

# Commands removed together with their arguments (layout, colour, references, notes).
_DROP_ARGS = {
    "textcolor": 1, "color": 1, "cellcolor": 1, "rowcolor": 1, "columncolor": 1, "hspace": 1, "vspace": 1,
    "hspace*": 1, "vspace*": 1, "phantom": 1, "hphantom": 1, "vphantom": 1, "rule": 2, "cite": 1, "citep": 1,
    "citet": 1, "ref": 1, "eqref": 1, "label": 1, "footnote": 1, "footnotemark": 0, "tnote": 1,
    "tablefootnote": 1, "cmidrule": 1, "cline": 1, "arrayrulecolor": 1, "setlength": 2, "raisebox": 1,
    "includegraphics": 1, "fontsize": 2, "SetCell": 1, "Block": 1, "parbox": 1, "adjustbox": 1,
}
# Row-level commands that are not content.
_ROW_NOISE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule|specialrule\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{[^{}]*\}|hdashline|"
    r"addlinespace(?:\s*\[[^\]]*\])?|endhead|endfirsthead|endfoot|endlastfoot|morecmidrules|"
    r"noalign\s*\{[^{}]*\}|centering|raggedright|raggedleft|small|footnotesize|scriptsize|tiny|"
    r"normalsize|large|Large|hfill|par|nobreak|newline|cr|strut|bigstrut(?:\[[a-z]\])?)\b")


@dataclass
class TexTable:
    grid: Grid
    env: str
    line: int                      # line of `\begin{env}` in the file (1-based)


def strip_comments(text: str) -> str:
    """Remove `%` comments (not `\\%`), keeping line breaks so line numbers stay right."""
    out = []
    for line in text.split("\n"):
        i = 0
        while True:
            j = line.find("%", i)
            if j < 0:
                out.append(line)
                break
            k, n = j - 1, 0
            while k >= 0 and line[k] == "\\":
                n += 1
                k -= 1
            if n % 2 == 0:                     # an unescaped %
                out.append(line[:j])
                break
            i = j + 1
    return "\n".join(out)


def _group(text: str, i: int, open_: str = "{", close: str = "}") -> int:
    """Index just past the group that opens at text[i] (== open_), or -1 when it never closes."""
    depth = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\n\r":
        i += 1
    return i


def _env_end(text: str, env: str, start: int) -> int:
    """Index of the `\\end{env}` that closes the environment whose body starts at `start` (nesting of
    the same environment counted), or -1."""
    pat = re.compile(r"\\(begin|end)\s*\{" + re.escape(env) + r"\}")
    depth = 1
    for m in pat.finditer(text, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start()
    return -1


def _split_top(s: str, sep_re: re.Pattern) -> list[str]:
    """Split at matches of `sep_re` that sit outside brace groups."""
    out, depth, last, i = [], 0, 0, 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n and s[i + 1] in "{}&%$#_ ":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(depth - 1, 0)
        elif depth == 0:
            m = sep_re.match(s, i)
            if m and m.end() > i:
                out.append(s[last:i])
                i = last = m.end()
                continue
        i += 1
    out.append(s[last:])
    return out


_ROW_SEP = re.compile(r"\\\\\*?(?:\s*\[[^\]]{0,20}\])?|\\tabularnewline\b|\\crcr\b")
_CELL_SEP = re.compile(r"&")
_MULTICOL = re.compile(r"\\multicolumn\s*\{\s*(\d+)\s*\}")
_MULTIROW = re.compile(r"\\multirow\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}\s*(?:\[[^\]]*\])?\s*")
_SETCELL = re.compile(r"\\SetCell\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}")


def _drop_command(s: str, name: str, nargs: int) -> str:
    pat = re.compile(r"\\" + re.escape(name) + r"(?![A-Za-z])\s*")
    out, i = [], 0
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:m.start()])
        j = m.end()
        while j < len(s) and s[j] == "[":                     # optional arguments
            k = _group(s, j, "[", "]")
            if k < 0:
                break
            j = _skip_ws(s, k)
        for _ in range(nargs):
            j = _skip_ws(s, j)
            if j < len(s) and s[j] == "{":
                k = _group(s, j)
                if k < 0:
                    break
                j = k
            elif j < len(s):
                j += 1 if s[j] != "\\" else len(re.match(r"\\[A-Za-z]+|\\.", s[j:]).group(0))
        i = j


_POW = re.compile(r"\s*(?:\\times|\\cdot|\\!\\times|×|\*|x)\s*10\s*\^\s*\{?\s*([-+−]?\s*\d{1,3})\s*\}?")
_E_POW = re.compile(r"(\d)\s*[eE]\s*\{?\s*([-+]?\d{1,3})\s*\}?(?![\d.])")
_CMD = re.compile(r"\\([A-Za-z]+)\*?")
_SYMBOLS = {
    "pm": "±", "mp": "±", "plusminus": "±", "times": "×", "cdot": "·", "minus": "-", "textminus": "-",
    "textless": "<", "textgreater": ">", "lt": "<", "gt": ">", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
    "sim": "~", "approx": "≈", "lesssim": "≤", "gtrsim": "≥", "dagger": " ", "ddagger": " ", "ast": " ",
    "star": " ", "S": " ", "P": " ", "textdagger": " ", "textasteriskcentered": " ", "%": "%",
    "infty": " inf ", "dots": " ", "ldots": " ", "cdots": " ", "quad": " ", "qquad": " ", "hline": " ",
    "textendash": "-", "textemdash": "-", "pmb": "", "checkmark": " yes ", "xmark": " no ",
}


def cell_text(raw: str) -> str:
    """A LaTeX cell as plain text for `parse_cell`."""
    s = raw
    s = _SETCELL.sub("", s)
    s = _MULTIROW.sub("", s)
    for name, n in _DROP_ARGS.items():
        if "\\" + name in s:
            s = _drop_command(s, name, n)
    s = s.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("\\#", "#").replace("\\$", "$")
    # thin spaces between digit groups (`1\,234`): kept as U+2009 so `1 234` reads as one number
    s = re.sub(r"(?<=\d)\s*(?:\\,|\\thinspace|\\;|\\:|\\!|~)\s*(?=\d{3}(?!\d))", "\u2009", s)
    s = re.sub(r"\\[,;:! ]|~", " ", s)
    s = _POW.sub(lambda m: " × 10^" + m.group(1).replace(" ", "").replace("−", "-"), s)
    # `\num{1.2e-3}` / `\SI{1.2}{\metre}` / `\tablenum{...}`: the first argument is the number
    s = re.sub(r"\\(?:num|SI|si|qty|tablenum|numlist|SIrange|ang)\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}(?:\s*\{[^{}]*\})?",
               r" \1 ", s)
    s = _E_POW.sub(r"\1e\2", s)
    s = s.replace("+-", "±").replace("+/-", "±")

    def sym(m: re.Match) -> str:
        return _SYMBOLS.get(m.group(1), " ")

    # superscripts: a numeric superscript is set off with `^` (as jats_tables does for <sup>);
    # `^{a}`, `^{*}` and `^\dagger` are footnote marks
    s = re.sub(r"\^\s*\{\s*([^{}]*)\}", lambda m: "^" + m.group(1) if re.match(r"\s*[-+−\d]", m.group(1)) else " ", s)
    s = re.sub(r"\^\s*(\\[A-Za-z]+|[*a-zA-Z])", " ", s)
    s = re.sub(r"_\s*\{[^{}]*\}|_\s*\S", " ", s)                    # subscripts are labels
    s = _CMD.sub(sym, s)
    s = s.replace("$", " ").replace("{", "").replace("}", "").replace("\\", " ")
    return re.sub(r"[ \t\r\n]+", " ", s).strip()      # not str.split(): keep U+2009 digit groups


def _rows(body: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in _split_top(body, _ROW_SEP):
        r = _ROW_NOISE.sub(" ", raw)
        r = _drop_command(r, "cmidrule", 1) if "\\cmidrule" in r else r
        r = _drop_command(r, "cline", 1) if "\\cline" in r else r
        if not r.strip():
            continue
        cells: list[str] = []
        for c in _split_top(r, _CELL_SEP):
            m = _MULTICOL.search(c)
            if m:
                n = max(1, min(int(m.group(1)), 100))
                # content is the third argument: \multicolumn{n}{spec}{content}
                j = _skip_ws(c, m.end())
                if j < len(c) and c[j] == "{":
                    k = _group(c, j)
                    j = _skip_ws(c, k if k > 0 else j)
                    if j < len(c) and c[j] == "{":
                        k2 = _group(c, j)
                        content = c[j + 1:k2 - 1] if k2 > 0 else c[j + 1:]
                    else:
                        content = c[j:]
                else:
                    content = ""
                cells.append(cell_text(content))
                cells.extend([""] * (n - 1))
            else:
                cells.append(cell_text(c))
        if any(cells):
            rows.append(cells)
    return rows


def _float_context(text: str, pos: int, floats: list[tuple[int, int]]) -> tuple[str, str]:
    """(caption, label) of the table float that holds position `pos`, else ('', '')."""
    for a, b in floats:
        if a <= pos < b:
            chunk = text[a:b]
            cap = lab = ""
            m = re.search(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", chunk)
            if m:
                j = m.end() - 1
                k = _group(chunk, j)
                cap = cell_text(chunk[j + 1:(k - 1 if k > 0 else j + 600)])[:300]
            m = re.search(r"\\label\s*\{([^{}]*)\}", chunk)
            if m:
                lab = m.group(1).strip()[:120]
            return cap, lab
    return "", ""


def tables(text: str) -> list[TexTable]:
    """Every tabular-like environment in one file's text, outermost and nested alike (a nested table is
    blanked inside its parent and read as its own table)."""
    text = strip_comments(text[:MAX_FILE_CHARS])
    floats = []
    for m in _FLOAT.finditer(text):
        e = _env_end(text, m.group(1), m.end())
        floats.append((m.start(), e if e > 0 else min(len(text), m.end() + 20000)))
    out: list[TexTable] = []
    for k, m in enumerate(_BEGIN.finditer(text)):
        env = m.group(1)
        j = _skip_ws(text, m.end())
        while j < len(text) and text[j] == "[":
            g = _group(text, j, "[", "]")
            if g < 0:
                break
            j = _skip_ws(text, g)
        nargs = _N_ARGS.get(env, 1)
        ok = True
        for _ in range(nargs):
            j = _skip_ws(text, j)
            if j < len(text) and text[j] == "{":
                g = _group(text, j)
                if g < 0:
                    ok = False
                    break
                j = g
            else:
                ok = False
                break
        if not ok:
            continue
        end = _env_end(text, env, j)
        if end < 0 or end - j > MAX_TABLE_CHARS:
            continue
        body = text[j:end]
        # blank nested tables (they are read on their own)
        body = re.sub(r"\\begin\s*\{(" + "|".join(re.escape(e) for e in ENVS) + r")\}.*?\\end\s*\{\1\}", " ", body,
                      flags=re.S)
        cells = _rows(body)
        if not cells:
            continue
        width = max(len(r) for r in cells)
        cells = [r + [""] * (width - len(r)) for r in cells]
        cap, lab = _float_context(text, m.start(), floats)
        line = text.count("\n", 0, m.start()) + 1
        tid = lab or f"{env}@{line}"
        out.append(TexTable(Grid(cells, 0, lab, tid, cap), env, line))
    return out


def row_major_sequences(g: Grid, file: str, locator: str, extra: dict) -> list[Sequence]:
    """Blocks of adjacent numeric columns read row by row (sources/interleave.py): a table of NumPy draws
    printed one matrix row per table row."""
    from .interleave import blocks
    cells = g.cells
    h = _header_rows(cells, g.header_rows)
    body = cells[h:]
    if len(body) < 2 or not body or len(body[0]) < 2:
        return []
    parsed = [[parse_cell(c) for c in row] for row in body]
    num = np.array([[p[0] for p in row] for row in parsed], dtype=np.float64)
    dec = np.array([[p[1] for p in row] for row in parsed])
    out = []
    for a, b, i0, vals in blocks(num):
        n = len(vals) // (b - a + 1)
        prec = 0.5 * 10.0 ** (-int(dec[i0:i0 + n, a:b + 1].max()))
        head = [" / ".join(dict.fromkeys(cells[i][j] for i in range(h) if cells[i][j])) or f"col {j + 1}" for j in (a, b)]
        ex = {**extra, "col": a + 1, "col_last": b + 1, "part": "row-major",
              "rows": list(range(h + i0 + 1, h + i0 + n + 1))}
        prov = Provenance("tex_table", file, locator, f"{head[0]} .. {head[1]} row-major"[:120], "row-major",
                          "family", None, ex)
        out.append(Sequence(vals, True, prov, prec, "data"))
    return out


def column_pair_sequences(g: Grid, file: str, locator: str, extra: dict) -> list[Sequence]:
    """Differences and ratios of neighbouring columns (sources/column_pairs.py): a printed column that is
    another plus, or times, generated noise."""
    from . import column_pairs as C
    cells = g.cells
    h = _header_rows(cells, g.header_rows)
    body = cells[h:]
    if len(body) < config.MIN_POINTS or len(body[0]) < 2:
        return []
    parsed = [[parse_cell(c) for c in row] for row in body]
    num = np.array([[p[0] for p in row] for row in parsed], dtype=np.float64)
    decimals = {j: max((int(row[j][1]) for row in parsed if np.isfinite(row[j][0])), default=0) for j in range(num.shape[1])}
    eligible = [j for j in range(num.shape[1]) if np.isfinite(num[:, j]).sum() >= config.MIN_POINTS]
    name = lambda j: " / ".join(dict.fromkeys(cells[i][j] for i in range(h) if cells[i][j])) or f"col {j + 1}"
    out = []
    for hi, op, lo, vals, prec in C.sequences(num, eligible, decimals):
        rows = C.rows_used(num[:, hi], num[:, lo], op)
        ex = {**extra, "cells": f"col {hi + 1} {op} col {lo + 1}", "rows": [int(h + i + 1) for i in rows],
              "extra_search_bits": config.COLUMN_PAIR_EXTRA_BITS}
        prov = Provenance("tex_table", file, locator, f"{name(hi)} {op} {name(lo)}"[:120], C.AXIS, "family", None, ex)
        out.append(Sequence(vals, True, prov, prec, "data"))
    return out


def extract_text(text: str, file: str, base_extra: dict | None = None) -> tuple[list[Sequence], int]:
    """(sequences, number of tables) of one TeX file's text. `file` labels the provenance (e.g.
    `2404.11809/tables/main.tex`)."""
    from .registry import column_pairs
    seqs: list[Sequence] = []
    tabs = tables(text)
    for t in tabs:
        ex = {**(base_extra or {}), "env": t.env, "line": t.line}
        loc = t.grid.label or f"{t.env} line {t.line}"
        for s in grid_sequences(t.grid, file, ex):
            s.provenance.source_kind = "tex_table"
            s.provenance.locator = loc
            seqs.append(s)
        about = {**ex, "table_id": t.grid.table_id, "table_label": t.grid.label, "caption": t.grid.caption}
        seqs += row_major_sequences(t.grid, file, loc, about)
        if column_pairs():
            seqs += column_pair_sequences(t.grid, file, loc, about)
    return seqs, len(tabs)


def extract(path: str, raise_errors: bool = False) -> list[Sequence]:
    from pathlib import Path
    try:
        raw = Path(path).read_bytes()
        return extract_text(raw.decode("utf-8", errors="replace"), str(path))[0]
    except Exception:  # noqa: BLE001
        if raise_errors:
            raise
        return []
