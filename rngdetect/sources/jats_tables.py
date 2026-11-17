"""Numeric columns (and rows of wide tables) from the tables of a JATS article.

Works on one parsed `<article>` element (xml.etree), so a corpus runner can stream a gzipped
shard of thousands of articles without writing anything to disk. Handles XHTML tables
(`tr`/`td`/`th` with `colspan`/`rowspan`) and OASIS/CALS tables (`row`/`entry`).

Cells are read for their leading number: `12.3 ± 4.5`, `0.85 (0.80–0.90)`, `23 (45%)`,
`−1.2`, `1,234.5`, `1.5e-3`, `3.4 × 10^-5`, `0,85` (decimal comma). When most numeric cells of a column also carry a second number (after `±`
or `(`), that second number becomes its own sequence (SDs, lower CIs, percentages). Censored
values (`<0.001`, `>100`) and ranges written as the first token are not numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import config
from .model import Provenance, Sequence

WIDE_MIN_COLS = 8
SUPPLEMENT_EXTS = (".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".txt")
_MINUS = "−‒–—﹣－"
# A comma is a decimal comma only where it cannot be a thousands separator: `0,85`, `12,5`, `1,2345`.
# `1,234` stays one thousand two hundred and thirty-four.
_DEC_COMMA = r"(?:0,\d+|\d+,\d{1,2}(?!\d)|\d+,\d{4,})"
_EXP = r"(?:[eE][-+]?\d{1,3}(?!\d))?"
_NUM = rf"[-+]?(?:{_DEC_COMMA}|(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?){_EXP}|[-+]?\.\d+{_EXP}"
_DEC_COMMA_TOK = re.compile(rf"[-+]?{_DEC_COMMA}")
# `3.4 × 10^-5` / `3.4 x 10-5` after the leading number: a power of ten (a caret or a sign is required,
# so `2 x 10 mm` and `2 x 100` are not read as one)
_POW10 = re.compile(r"^\s*[×x*·]\s*10\s*(?:\^\s*([-+]?\d{1,3})|([-+]\d{1,3}))(?!\d)")
# no-break, thin and narrow no-break spaces between digit groups: `1 234.5`
_GROUP_SPACE = re.compile("(?<=\\d)[\u00a0\u2009\u202f](?=\\d{3}(?!\\d))")
_LEAD = re.compile(rf"^\s*({_NUM})(?![\d.,]*\s*[-–]\s*\d)")      # not a range "12-15" as the first token
_SECOND = re.compile(rf"(?:±|\+/-|\+-|\()\s*({_NUM})")
_CENSORED = re.compile(r"^\s*[<>≤≥≈~]")
_XLINK = "{http://www.w3.org/1999/xlink}href"


def _ln(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


# The Europe PMC dump is double-encoded: UTF-8 bytes were decoded as Latin-1 and re-encoded, so
# U+2212 minus arrives as "\u00e2\u0088\u0092" and "\u00b1" as "\u00c2\u00b1". Each run of such characters is
# re-decoded on its own; text that is already clean (or not repairable) is left as it is.
_MOJIBAKE = re.compile("[\u00c2-\u00f4][\u0080-\u00bf]+")


def _demojibake_run(m: re.Match) -> str:
    try:
        return m.group(0).encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return m.group(0)


def fix_text(s: str) -> str:
    # A few articles were double-encoded twice ("Ã\u0082Â°" for "°"): repeat until stable.
    for _ in range(3):
        if not s:
            return s
        t = _MOJIBAKE.sub(_demojibake_run, s)
        if t == s:
            return t
        s = t
    return s


def _text(el) -> str:
    return " ".join(fix_text("".join(el.itertext())).split())


def _iter_cell_text(el):
    if el.text:
        yield el.text
    for c in el:
        if isinstance(c.tag, str):
            # a superscript that starts with a digit or sign is a footnote mark or an exponent; without a
            # separator `12.3<sup>1</sup>` would read as 12.31
            if _ln(c.tag) == "sup" and re.match(r"\s*[-+−\d]", "".join(c.itertext())):
                yield "^"
            yield from _iter_cell_text(c)
        if c.tail:
            yield c.tail


def _cell_text(el) -> str:
    """Text of a table cell; numeric superscripts are set off with `^`."""
    return " ".join(fix_text("".join(_iter_cell_text(el))).split())


def _norm(s: str) -> str:
    for ch in _MINUS:
        s = s.replace(ch, "-")
    return s.replace(" ", " ").replace(" ", " ")


def _to_float(tok: str, exp10: int = 0) -> tuple[float, int]:
    """Value and printed decimals of a number token. With an exponent (in the token or `exp10`) the
    decimals are those of the value itself: `1.5e-3` has 4."""
    mant, _, e = tok.replace("E", "e").partition("e")
    exp = (int(e) if e else 0) + exp10
    mant = mant.replace(",", ".") if _DEC_COMMA_TOK.fullmatch(mant) else mant.replace(",", "")
    dec = len(mant.split(".", 1)[1]) if "." in mant else 0
    if exp:
        return float(f"{mant}e{exp}"), max(dec - exp, 0)
    return float(mant), dec


def parse_cell(raw: str) -> tuple[float, int, float, int]:
    """(value, decimals, second value, second decimals); NaN where absent."""
    s = _norm(_GROUP_SPACE.sub("", fix_text(raw))).strip()
    if not s or _CENSORED.match(s):
        return np.nan, 0, np.nan, 0
    m = _LEAD.match(s)
    if not m:
        return np.nan, 0, np.nan, 0
    rest = s[m.end():]
    # the leading number must be the cell's main content, not the start of free text ("3 patients ...")
    if re.match(r"\s*[A-Za-z]{3,}", rest) and not re.match(r"\s*\(", rest):
        return np.nan, 0, np.nan, 0
    mp = _POW10.match(rest)
    if mp and "e" not in m.group(1).lower():
        v, d = _to_float(m.group(1), int(mp.group(1) or mp.group(2)))
        rest = rest[mp.end():]
    else:
        v, d = _to_float(m.group(1))
    m2 = _SECOND.search(rest)
    if m2:
        v2, d2 = _to_float(m2.group(1))
        return v, d, v2, d2
    return v, d, np.nan, 0


@dataclass
class Grid:
    cells: list[list[str]]          # rows x cols, '' where empty
    header_rows: int
    label: str
    table_id: str
    caption: str


def _rows(table) -> tuple[list, int]:
    """All row elements in document order and how many sit in thead."""
    rows, n_head = [], 0
    for el in table.iter():
        name = _ln(el.tag)
        if name in ("tr", "row"):
            rows.append(el)
    for el in table.iter():
        if _ln(el.tag) == "thead":
            n_head += sum(1 for r in el.iter() if _ln(r.tag) in ("tr", "row"))
    return rows, n_head


def _grid(table) -> tuple[list[list[str]], int]:
    rows, n_head = _rows(table)
    grid: list[list[str]] = []
    pending: dict[int, tuple[str, int]] = {}            # col -> (text, rows still to fill)
    for r in rows:
        out: list[str] = []
        col = 0

        def fill():
            nonlocal col
            while col in pending:
                txt, left = pending[col]
                out.append(txt)
                if left <= 1:
                    del pending[col]
                else:
                    pending[col] = (txt, left - 1)
                col += 1

        for c in r:
            if _ln(c.tag) not in ("td", "th", "entry"):
                continue
            fill()
            txt = _cell_text(c)
            try:
                cs = max(1, min(int(c.get("colspan", 1)), 200))
            except ValueError:
                cs = 1
            try:
                rs = max(1, min(int(c.get("rowspan", 1)), 2000))
            except ValueError:
                rs = 1
            for k in range(cs):
                out.append(txt if k == 0 else "")
                if rs > 1:
                    pending[col] = (txt if k == 0 else "", rs - 1)
                col += 1
        fill()
        # spans from earlier rows that extend past this row's last cell
        for cc in sorted(k for k in pending if k >= col):
            while col < cc:
                out.append("")
                col += 1
            txt, left = pending[cc]
            out.append(txt)
            if left <= 1:
                del pending[cc]
            else:
                pending[cc] = (txt, left - 1)
            col += 1
        grid.append(out)
    width = max((len(r) for r in grid), default=0)
    return [r + [""] * (width - len(r)) for r in grid], n_head


def tables(article) -> list[Grid]:
    out = []
    for tw in article.iter():
        if _ln(tw.tag) != "table-wrap":
            continue
        label = caption = ""
        for ch in tw:
            if _ln(ch.tag) == "label":
                label = _text(ch)
            elif _ln(ch.tag) == "caption":
                caption = _text(ch)[:300]
        for k, t in enumerate(el for el in tw.iter() if _ln(el.tag) == "table"):
            cells, n_head = _grid(t)
            if cells:
                tid = tw.get("id", "") + (f"#{k}" if k else "")
                out.append(Grid(cells, n_head, label, tid, caption))
    return out


def _monotone(v: np.ndarray) -> bool:
    d = np.diff(v)
    return bool(np.all(d >= 0) or np.all(d <= 0))


def _seq(vals: list[float], decs: list[int], axis: str, file: str, locator: str, label: str,
         extra: dict) -> Sequence | None:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) < config.MIN_POINTS or np.ptp(v) <= 0 or _monotone(v):
        return None
    prec = 0.5 * 10.0 ** (-max(decs))
    prov = Provenance("jats_table", file, locator, label[:120], axis, "family", None, extra)
    return Sequence(v, True, prov, prec, "data")


def _header_rows(cells: list[list[str]], n_head: int) -> int:
    if n_head:
        return n_head
    # no thead: leading rows that are mostly non-numeric are headers
    h = 0
    for row in cells[:3]:
        filled = [c for c in row if c]
        num = sum(1 for c in filled if not np.isnan(parse_cell(c)[0]))
        if filled and num <= 0.25 * len(filled):
            h += 1
        else:
            break
    return h


def grid_sequences(g: Grid, file: str, base_extra: dict | None = None) -> list[Sequence]:
    base_extra = dict(base_extra or {})
    cells = g.cells
    h = _header_rows(cells, g.header_rows)
    body = cells[h:]
    if len(body) < 1:
        return []
    width = len(cells[0])
    parsed = [[parse_cell(c) for c in row] for row in body]
    locator = g.label or g.table_id or "table"
    base_extra.update({"table_id": g.table_id, "table_label": g.label, "caption": g.caption})
    out: list[Sequence] = []
    for j in range(width):
        header = " / ".join(dict.fromkeys(cells[i][j] for i in range(h) if cells[i][j])) or f"col {j + 1}"
        filled = [i for i, row in enumerate(body) if row[j]]
        pts = [(i, parsed[i][j]) for i in filled if not np.isnan(parsed[i][j][0])]
        if len(pts) < config.MIN_POINTS or len(pts) < 0.5 * len(filled):
            continue
        ex = {**base_extra, "col": j + 1, "part": "value", "rows": [h + i + 1 for i, _ in pts]}
        s = _seq([p[0] for _, p in pts], [p[1] for _, p in pts], "column", file, locator, header, ex)
        if s is not None:
            out.append(s)
        sec = [(i, p) for i, p in pts if not np.isnan(p[2])]
        if len(sec) >= config.MIN_POINTS and len(sec) >= 0.5 * len(pts):
            ex2 = {**base_extra, "col": j + 1, "part": "second", "rows": [h + i + 1 for i, _ in sec]}
            s2 = _seq([p[2] for _, p in sec], [p[3] for _, p in sec], "column", file, locator,
                      header + " [2nd]", ex2)
            if s2 is not None:
                out.append(s2)
    if width >= WIDE_MIN_COLS:
        for i, row in enumerate(parsed):
            pts = [p for p in row if not np.isnan(p[0])]
            if len(pts) >= config.MIN_POINTS:
                label = next((c for c in body[i] if c and np.isnan(parse_cell(c)[0])), f"row {h + i + 1}")
                ex = {**base_extra, "row": h + i + 1, "part": "value"}
                s = _seq([p[0] for p in pts], [p[1] for p in pts], "row", file, locator, label, ex)
                if s is not None:
                    out.append(s)
    return out


@dataclass
class ArticleTables:
    pmcid: str | None
    pmcid_ver: str | None
    sequences: list[Sequence] = field(default_factory=list)
    n_tables: int = 0
    links: list[dict] = field(default_factory=list)     # supplements and PDF, for later phases
    year: int | None = None
    error: str | None = None


def _ids(article) -> tuple[str | None, str | None, int | None]:
    pmcid = ver = None
    year = None
    for el in article.iter():
        name = _ln(el.tag)
        if name == "article-id":
            t = el.get("pub-id-type")
            if t in ("pmcid", "pmc") and pmcid is None:
                v = "".join(el.itertext()).strip().upper()
                pmcid = v if v.startswith("PMC") else "PMC" + v
            elif t == "pmcid-ver":
                ver = "".join(el.itertext()).strip()
        elif name == "pub-date" and year is None:
            for y in el:
                if _ln(y.tag) == "year":
                    try:
                        year = int("".join(y.itertext()).strip()[:4])
                    except ValueError:
                        pass
        elif name == "body":
            break
    return pmcid, ver, year


def _links(article) -> list[dict]:
    out = []
    for el in article.iter():
        name = _ln(el.tag)
        href = el.get(_XLINK)
        if not href:
            continue
        low = href.lower()
        if name in ("media", "supplementary-material", "inline-supplementary-material") and low.endswith(SUPPLEMENT_EXTS):
            out.append({"kind": "sheet", "href": href, "ext": Path(low).suffix})
        elif name == "self-uri" and (low.endswith(".pdf") or el.get("content-type") == "pmc-pdf"):
            out.append({"kind": "pdf", "href": href, "ext": ".pdf"})
    return out


def extract_article(article, shard: str = "") -> ArticleTables:
    """Sequences from every table of one `<article>` element, plus its supplement/PDF links."""
    pmcid, ver, year = _ids(article)
    res = ArticleTables(pmcid, ver, year=year)
    file = ver or pmcid or "unknown"
    try:
        grids = tables(article)
        res.n_tables = len(grids)
        for g in grids:
            res.sequences.extend(grid_sequences(g, file, {"pmcid": pmcid, "shard": shard}))
        res.links = _links(article)
    except Exception as e:  # noqa: BLE001  (one malformed table must not lose the shard)
        res.error = f"{type(e).__name__}: {e}"
    return res
