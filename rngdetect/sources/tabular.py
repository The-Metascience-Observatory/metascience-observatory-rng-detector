"""Numeric columns (and rows of wide tables) from spreadsheets, delimited text, R data (.rds,
.RData, .rda), SPSS (.sav, .zsav, .por), Stata (.dta), SAS (.sas7bdat, .xpt) and MATLAB (.mat)
files."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from . import column_pairs as column_pairs_mod
from .model import Provenance, Sequence

WIDE_MIN_COLS = 8


def _decimals(values: np.ndarray) -> int:
    for d in range(0, 10):
        if np.all(np.abs(np.round(values, d) - values) < 1e-9):
            return d
    return 10


OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
BIFF_BOF = {b"\x09\x00", b"\x09\x02", b"\x09\x04", b"\x09\x08"}   # bare BIFF2-5 streams (pre-OLE Excel)


def _sniff(path: Path) -> str:
    """The file's real format from its first bytes: 'xlsx', 'xls', 'html' or 'text'.

    Supplement file names often lie: R and genomics tools write tab-separated text named .xls,
    and old Excel 'Save as web page' writes HTML named .xls."""
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if head[:4] == b"PK\x03\x04":
        return "xlsx"
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "text"                                       # UTF-16 text (Excel's "Unicode Text")
    # a bare BIFF stream starts with a BOF record: id, then a 2-byte length of 4-16. The length check
    # keeps UTF-16 text that starts with a tab (09 00) out of xlrd.
    if head[:8] == OLE2_MAGIC or (head[:2] in BIFF_BOF and head[2:4] in (b"\x04\x00", b"\x06\x00", b"\x08\x00", b"\x10\x00")):
        return "xls"
    lead = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if lead.startswith((b"<html", b"<!doctype html", b"<table")) or (lead.startswith(b"<") and b"<table" in head.lower()):
        return "html"
    return "text"


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    head = raw[:4096]
    if len(head) >= 8 and b"\x00" in head:                   # UTF-16 without a BOM: every other byte is NUL
        odd, even = head[1::2].count(0), head[0::2].count(0)
        if odd > 0.4 * len(head) / 2 and even < 0.05 * len(head) / 2:
            return raw.decode("utf-16-le", errors="replace")
        if even > 0.4 * len(head) / 2 and odd < 0.05 * len(head) / 2:
            return raw.decode("utf-16-be", errors="replace")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


_MINUS = str.maketrans({c: "-" for c in "−‒–—﹣－"})
_THOUSANDS = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# a comma that cannot be a thousands separator: `0,85`, `12,5`, `1,2345`
_DEC_COMMA = re.compile(r"[-+]?(?:0,\d+|\d+,\d{1,2}|\d+,\d{4,})(?:[eE][-+]?\d+)?")
_ANY_COMMA = re.compile(r"[-+]?\d+,\d+(?:[eE][-+]?\d+)?")


def _clean(t: str) -> str:
    t = t.strip().translate(_MINUS)
    return t[:-1].rstrip() if t.endswith("%") else t


def _cell_float(v, dec_comma: bool = False) -> float:
    """A cell as a float, NaN when it is not one number. Text cells may use a unicode minus, a
    trailing `%`, thousands separators (`1,234.5`) or a decimal comma (`0,85`). `1,234` is ambiguous:
    it is 1234 unless `dec_comma` says the column uses decimal commas."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        t = v.strip()
        if 0 < len(t) <= 40:                     # long strings are never one number
            t = _clean(t)
            if "_" in t:                         # float() takes 1_000; a cell written so is not a number
                return np.nan
            if "," in t:
                if _DEC_COMMA.fullmatch(t) or (dec_comma and _ANY_COMMA.fullmatch(t)):
                    t = t.replace(",", ".")
                elif _THOUSANDS.fullmatch(t):
                    t = t.replace(",", "")
                else:
                    return np.nan
            try:
                return float(t)
            except ValueError:
                return np.nan
    return np.nan


def _uses_decimal_comma(cells) -> bool:
    """True when a column's text cells show a decimal comma (`0,85`) and none shows a decimal point."""
    seen = False
    for v in cells:
        if isinstance(v, str) and len(v) <= 40:
            if "," in v:
                seen = seen or bool(_DEC_COMMA.fullmatch(_clean(v)))
            elif "." in v and re.search(r"\d\.\d", v):
                return False
    return seen


def _to_float(col: pd.Series) -> pd.Series:
    """Cells as floats, non-numbers as NaN. Replaces pd.to_numeric(errors="coerce"), which segfaults
    inside pandas' C parser on some text cells from real supplements (pandas 2.3)."""
    if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
        # to_numpy with na_value also handles nullable integer columns (pd.NA), which astype rejects
        return pd.Series(col.to_numpy(dtype=np.float64, na_value=np.nan), index=col.index, dtype=np.float64)
    cells = col.to_numpy(dtype=object)
    dc = _uses_decimal_comma(cells)
    return pd.Series([_cell_float(v, dc) for v in cells], index=col.index, dtype=np.float64)


def _read_text(path: Path, max_rows: int | None, sep_hint: str | None = None) -> dict[str, pd.DataFrame]:
    """Delimited text of any width: the separator is chosen from the first lines, and ragged rows
    (title lines, notes) are padded rather than dropped."""
    import csv
    import io
    from itertools import islice
    if max_rows is None:
        raw = path.read_bytes()
    else:
        # Only the rows that will be used are read: a 1 GB file must not cost a worker several GB.
        # (Binary lines end at a 0x0A byte, which also splits UTF-16 at its line ends; joining the
        # pieces gives back the exact bytes.)
        with open(path, "rb") as fh:
            raw = b"".join(islice(fh, max_rows + 1))
    lines = _decode(raw).splitlines()
    if max_rows is not None:
        lines = lines[:max_rows]
    sample = [l for l in lines[:50] if l.strip()]
    if not sample:
        return {}
    sep = sep_hint
    if sep is None:
        # Tab, semicolon and bar first: a file that has the same number of them on most lines is
        # separated by them, even when commas outnumber them (decimal commas: `1,34;8,47;7,64`).
        for c in ("\t", ";", "|"):
            per = [l.count(c) for l in sample]
            mode = max(set(per), key=per.count)
            if mode > 0 and per.count(mode) >= 0.7 * len(sample):
                sep = c
                break
        else:
            counts = {c: sum(l.count(c) for l in sample) for c in ("\t", ",", ";", "|")}
            sep, n = max(counts.items(), key=lambda kv: kv[1])
            if n < len(sample) / 2:
                sep = None                                   # whitespace-separated (or a single column)
    if sep is None:
        rows = [l.split() for l in lines]
    else:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=sep))
    width = max((len(r) for r in rows), default=0)
    if width == 0:
        return {}
    return {"": pd.DataFrame([r + [None] * (width - len(r)) for r in rows]).replace("", None)}


SHEET_EXTS = (".xlsx", ".xlsm", ".xlsb", ".xls", ".csv", ".tsv", ".txt")
R_EXTS = (".rds", ".rdata", ".rda")
SPSS_EXTS = (".sav", ".zsav", ".por")
STATA_EXTS = (".dta",)
SAS_EXTS = (".sas7bdat", ".xpt")
MATLAB_EXTS = (".mat",)
STAT_EXTS = SPSS_EXTS + STATA_EXTS + SAS_EXTS


def _labelled(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    """A typed data frame (R, SPSS) with its variable names kept in attrs["header"] and the
    columns renumbered, the shape `extract` expects. Values stay typed: no header row is inserted,
    so numeric columns keep the fast path in `_to_float`."""
    if max_rows is not None:
        df = df.head(max_rows)
    header = ["value" if c is None or str(c) in ("", "None") else str(c) for c in df.columns]   # unnamed R vector
    df = df.set_axis(range(df.shape[1]), axis=1).reset_index(drop=True)
    df.attrs["header"] = header
    return df


def _read_r(path: Path, max_rows: int | None) -> dict[str, pd.DataFrame]:
    """Data frames, matrices and vectors from .rds / .RData / .rda, parsed by pyreadr (librdata).
    R itself is never run, so a crafted file cannot execute code (CVE-2024-27322 affects R < 4.4)."""
    import pyreadr
    res = pyreadr.read_r(str(path))
    return {("" if name is None else str(name)): _labelled(df, max_rows)
            for name, df in res.items() if df is not None and not df.empty}


_PYREADSTAT = {".sav": "read_sav", ".zsav": "read_sav", ".por": "read_por", ".dta": "read_dta",
               ".sas7bdat": "read_sas7bdat", ".xpt": "read_xport"}


def _read_stat(path: Path, max_rows: int | None) -> dict[str, pd.DataFrame]:
    """SPSS (.sav, .zsav, .por), Stata (.dta) and SAS (.sas7bdat, .xpt) via pyreadstat (ReadStat).
    Value labels are not applied: labelled variables keep their stored numeric codes."""
    import pyreadstat
    fn = getattr(pyreadstat, _PYREADSTAT[path.suffix.lower()])
    kw = {"row_limit": max_rows or 0}
    if fn.__name__ in ("read_sav", "read_dta", "read_por"):
        kw["apply_value_formats"] = False
    df, _meta = fn(str(path), **kw)
    return {"": _labelled(df, max_rows)} if not df.empty else {}


MAT_MAX_ELEMENTS = 50_000_000          # per variable (400 MB as float64); larger ones are skipped


def _mat_frame(a: np.ndarray, max_rows: int | None, name: str) -> pd.DataFrame | None:
    """A numeric MATLAB array as a frame: vectors (either orientation) become one column; a matrix
    keeps its columns (MATLAB fills `rand(n, k)` column by column, so a column is consecutive
    draws); arrays of 3+ dimensions are folded to (rows, everything else)."""
    a = np.asarray(a)
    if a.dtype.kind not in "biuf" or a.size == 0 or a.size > MAT_MAX_ELEMENTS:
        return None
    if a.ndim == 0:
        return None
    if a.ndim == 1:
        a = a[:, None]
    elif a.ndim == 2 and a.shape[0] == 1:
        a = a.T
    elif a.ndim > 2:
        a = a.reshape(a.shape[0], -1, order="F")
    if max_rows is not None:
        a = a[:max_rows]
    cols = [name] if a.shape[1] == 1 else [f"{name}(:,{j + 1})" for j in range(a.shape[1])]
    return pd.DataFrame(a.astype(np.float64), columns=cols)


def _mat_walk(name: str, v, out: dict, max_rows: int | None, depth: int = 0) -> None:
    """Numeric arrays from a loadmat value, descending into structs and cell arrays."""
    if depth > 4 or len(out) >= 1000:
        return
    if isinstance(v, np.ndarray) and v.dtype.names:                       # struct array
        for i, rec in enumerate(v.flat):
            if i >= 50:
                break
            sub = name if v.size == 1 else f"{name}({i + 1})"
            for f in v.dtype.names:
                _mat_walk(f"{sub}.{f}", rec[f], out, max_rows, depth + 1)
    elif isinstance(v, np.ndarray) and v.dtype == object:                  # cell array
        for i, item in enumerate(v.flat):
            if i >= 200:
                break
            _mat_walk(f"{name}{{{i + 1}}}", item, out, max_rows, depth + 1)
    else:
        df = _mat_frame(v, max_rows, name)
        if df is not None:
            out[name] = _labelled(df, None)


def _read_mat(path: Path, max_rows: int | None) -> dict[str, pd.DataFrame]:
    """MATLAB .mat: v4-v7 through scipy.io, v7.3 (HDF5) through h5py. One sheet per numeric variable
    (struct fields as `s.field`, cells as `c{k}`); variables over MAT_MAX_ELEMENTS are skipped."""
    import h5py
    import scipy.io
    if h5py.is_hdf5(str(path)):                                          # v7.3 = HDF5
        return _read_mat_h5(path, max_rows)
    import warnings
    out: dict[str, pd.DataFrame] = {}
    try:
        info = scipy.io.whosmat(str(path))
    except TypeError:
        # whosmat cannot size MATLAB objects (table, datetime, ... stored as opaque "subsystem" data):
        # scipy raises "'NoneType' object is not iterable". loadmat still reads the file; the variables
        # are then size-checked one by one (_mat_frame) instead of before loading.
        info = None
    if info is not None:
        keep = [n for n, shape, _cls in info if int(np.prod(shape)) <= MAT_MAX_ELEMENTS]
        if not keep:
            return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # "Duplicate variable name 'None'" from opaque objects
        data = scipy.io.loadmat(str(path), variable_names=keep if info is not None else None,
                                squeeze_me=False, mat_dtype=False)
    for n, v in data.items():
        if n.startswith("__") or type(v).__name__ == "MatlabOpaque":
            continue
        _mat_walk(n, v, out, max_rows)
    return out


def _read_mat_h5(path: Path, max_rows: int | None) -> dict[str, pd.DataFrame]:
    import h5py
    out: dict[str, pd.DataFrame] = {}

    def visit(name, obj):
        if len(out) >= 1000 or not isinstance(obj, h5py.Dataset) or name.startswith("#refs#"):
            return
        if obj.dtype.kind not in "biuf" or obj.size == 0 or obj.size > MAT_MAX_ELEMENTS:
            return
        # MATLAB writes column-major, so HDF5 sees the transpose: (cols, rows) for a 2-D matrix
        a = obj[()]
        a = a.T if a.ndim >= 2 else a
        df = _mat_frame(a, max_rows, name.replace("/", "."))
        if df is not None:
            out[name.replace("/", ".")] = _labelled(df, None)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return out


def _resolve(path: Path) -> Path:
    """A real file for `path`, extracting it first when it names an archive member (`a.zip::x.csv`)."""
    from .archive import SEP, local_path
    return local_path(str(path)) if SEP in str(path) else path


def _read(path: Path, max_rows: int | None = None, engine: str | None = None) -> dict[str, pd.DataFrame]:
    path = _resolve(Path(path))
    suf = path.suffix.lower()
    if suf in R_EXTS:
        return _read_r(path, max_rows)
    if suf in STAT_EXTS:
        return _read_stat(path, max_rows)
    if suf in MATLAB_EXTS:
        return _read_mat(path, max_rows)
    if suf not in SHEET_EXTS:
        return {}
    kind = _sniff(path)
    if kind == "xlsx" and suf == ".xlsb" and engine is None:
        engine = "calamine"                     # binary workbook: openpyxl cannot read it
    if kind in ("xlsx", "xls"):
        primary = engine or ("openpyxl" if kind == "xlsx" else "xlrd")
        try:
            return pd.read_excel(path, sheet_name=None, header=None, nrows=max_rows, engine=primary)
        except Exception:
            # openpyxl rejects many workbooks written by non-Excel tools (bad styles, missing parts,
            # ODS zipped as .xlsx); calamine (Rust) is more forgiving. Callers that need crash
            # isolation run this in a child process (pmc_sheets.extract_isolated).
            try:
                import python_calamine  # noqa: F401
            except ImportError:
                raise
            return pd.read_excel(path, sheet_name=None, header=None, nrows=max_rows, engine="calamine")
    if kind == "html":
        tables = pd.read_html(path, header=None)
        return {f"table {i + 1}": (t.head(max_rows) if max_rows else t) for i, t in enumerate(tables)}
    return _read_text(path, max_rows, "\t" if suf == ".tsv" else None)


def _sequence(vals: np.ndarray, kind_axis: str, path: str, sheet: str, label: str, rng: str,
              prec: float | None = None) -> Sequence | None:
    vals = vals[np.isfinite(vals)]
    if len(vals) < config.MIN_POINTS or np.ptp(vals) <= 0:
        return None
    if np.all(np.diff(vals) >= 0) or np.all(np.diff(vals) <= 0):      # monotone: index or sorted column
        return None
    if prec is None:
        prec = 0.5 * 10.0 ** (-_decimals(vals))
    prov = Provenance("tabular", path, f"sheet {sheet}" if sheet else "", label, kind_axis, "family", None, {"cells": rng})
    return Sequence(vals, True, prov, prec, "data")


def sequence_cells(path: str | Path, sheet: str, cells: str, max_rows: int | None = None,
                   engine: str | None = None) -> list[tuple[int, int, float]]:
    """(row, col, value), 0-based in the frame `_read` returns, of every value `extract` kept for
    the sequence labelled `cells` ('col N', 'row N' or a column pair such as 'col 4 minus col 3', 1-based;
    a pair gives the first column's cells with the difference or ratio as the value) on `sheet`: the i-th entry is the
    sequence's i-th value, so a hit's obs_start:obs_end slice maps back to cells."""
    sheets = _read(Path(path), max_rows, engine)
    df = sheets.get(sheet if sheet is not None else "")
    if df is None:
        df = sheets.get(next(iter(sheets))) if len(sheets) == 1 else None
    if df is None:
        return []
    if column_pairs_mod.is_pair(cells):
        hi, op, lo = column_pairs_mod.parse(cells)
        if max(hi, lo) >= df.shape[1]:
            return []
        a, b = (_to_float(df.iloc[:, j]).to_numpy(dtype=np.float64) for j in (hi, lo))
        rows = column_pairs_mod.rows_used(a, b, op)
        vals = column_pairs_mod.combine(a[rows], b[rows], op)
        return [(int(i), hi, float(v)) for i, v in zip(rows, vals) if np.isfinite(v)]
    axis, k = cells.split()
    k = int(k) - 1
    if axis == "col":                                       # only that column is converted
        vals = _to_float(df.iloc[:, k]).to_numpy(dtype=np.float64) if k < df.shape[1] else np.array([])
    else:
        vals = df.apply(_to_float).iloc[k].to_numpy(dtype=np.float64)
    out = []
    for i, v in enumerate(vals):
        if np.isfinite(v):
            out.append((i, k, float(v)) if axis == "col" else (k, i, float(v)))
    return out


ROWS_SKIPPED: list[tuple[str, int]] = []      # (file, row sequences not read) since the caller last cleared it


def extract(path: str | Path, max_rows: int | None = None, raise_errors: bool = False,
            engine: str | None = None, max_row_seqs: int | None = None,
            row_major: bool = False, column_pairs: bool = False) -> list[Sequence]:
    """`engine` forces the workbook reader (e.g. "calamine" after openpyxl crashed on the file).
    `max_row_seqs` caps the row sequences of the file (columns are never capped); what is left out is
    recorded in ROWS_SKIPPED. `row_major` adds blocks of adjacent columns read row by row (axis
    'row-major', sources/interleave.py): a NumPy matrix filled with draws row by row. `column_pairs`
    adds differences and ratios of neighbouring columns (axis 'column-pair', sources/column_pairs.py):
    one column that is another plus, or times, generated noise."""
    path = Path(path)
    n_rows = n_rows_skipped = n_pairs = 0
    pairs: list[Sequence] = []                      # after every other sequence of the file
    try:
        sheets = _read(path, max_rows, engine)
    except Exception:
        if raise_errors:
            raise
        return []
    out: list[Sequence] = []
    for sheet, df in sheets.items():
        if df is None or df.empty:
            continue
        names = df.attrs.get("header")             # variable names of R / SPSS frames
        # One float array for the sheet. Per-column pandas calls made a 2 x 20,000 matrix take minutes.
        if all(pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t) for t in df.dtypes):
            num = df.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            num = df.apply(_to_float).to_numpy(dtype=np.float64)
        nonempty = df.notna().to_numpy()
        n_filled = nonempty.sum(axis=0)
        n_finite = np.isfinite(num).sum(axis=0)
        cols = range(num.shape[1]) if num.shape[0] >= config.MIN_POINTS else ()
        eligible: list[tuple[int, str]] = []
        for j in cols:
            if n_filled[j] == 0 or n_finite[j] < 0.5 * n_filled[j] or n_finite[j] < config.MIN_POINTS:
                continue
            header = names[j] if names is not None else str(df.iat[int(np.argmax(nonempty[:, j])), j])
            eligible.append((j, f"{header}"))
            s = _sequence(num[:, j], "column", str(path), sheet, f"{header}", f"col {j + 1}")
            if s is not None:
                out.append(s)
        if column_pairs and n_pairs < column_pairs_mod.PAIRS_PER_FILE:
            head = dict(eligible)
            left = column_pairs_mod.PAIRS_PER_FILE - n_pairs
            n_pairs += min(left, len(column_pairs_mod.candidate_pairs(list(head))))
            for hi, op, lo, vals, prec in column_pairs_mod.sequences(num, list(head), _decimals, left):
                s = _sequence(vals, column_pairs_mod.AXIS, str(path), sheet, f"{head[hi]} {op} {head[lo]}",
                              f"col {hi + 1} {op} col {lo + 1}", prec)
                if s is not None:
                    s.provenance.extra["extra_search_bits"] = config.COLUMN_PAIR_EXTRA_BITS
                    pairs.append(s)
        if num.shape[1] >= WIDE_MIN_COLS:
            for i in range(num.shape[0]):
                row = num[i]
                if np.isfinite(row).sum() >= config.MIN_POINTS:
                    if max_row_seqs is not None and n_rows >= max_row_seqs:
                        n_rows_skipped += 1
                        continue
                    n_rows += 1
                    label = (f"row {i + 1}" if names is not None
                             else str(df.iat[i, int(np.argmax(nonempty[i]))]) if nonempty[i].any() else f"row{i}")
                    s = _sequence(row, "row", str(path), sheet, label, f"row {i + 1}")
                    if s is not None:
                        out.append(s)
        if row_major:
            from .interleave import blocks
            for a, b, i0, vals in blocks(num):
                head = [str(names[j]) if names is not None else f"col {j + 1}" for j in (a, b)]
                s = _sequence(vals, "row-major", str(path), sheet, f"{head[0]} .. {head[1]} row-major",
                              f"cols {a + 1}-{b + 1} row-major from row {i0 + 1}")
                if s is not None:
                    out.append(s)
    if n_rows_skipped:
        ROWS_SKIPPED.append((str(path), n_rows_skipped))
    return out + pairs
