"""Map a file to the adapters that can read it."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

from .model import Sequence

_PDF = {".pdf"}
_SVG = {".svg"}
_RASTER = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_TABULAR = {".xlsx", ".xlsm", ".xlsb", ".xls", ".csv", ".tsv", ".txt",
            ".rds", ".rdata", ".rda",          # R data, read with pyreadr (R is never run)
            ".sav", ".zsav", ".por",           # SPSS, read with pyreadstat
            ".dta",                            # Stata, read with pyreadstat
            ".sas7bdat", ".xpt",               # SAS, read with pyreadstat
            ".mat"}                            # MATLAB, scipy.io (v4-v7) or h5py (v7.3)
# supported members inside are read (archive.py); ".gz" covers .tar.gz and single gzipped files
_ARCHIVE = {".zip", ".rar", ".7z", ".tar", ".tgz", ".gz"}
_DOCX = {".docx", ".doc"}                  # Word tables (docx_tables.py; .doc via LibreOffice)
_XML = {".xml"}
_HTML = {".html", ".htm"}

SUPPORTED = _PDF | _SVG | _RASTER | _TABULAR | _XML | _HTML | _ARCHIVE | _DOCX

# Raster figures (image files, and images embedded in PDFs) are read only on request. Marker
# detection in images is tested on generated plots and on one published figure known in advance
# (the JPEG scatter of 10.1057/s41599-025-04878-w, Fig. 2); no screen has yet found a paper
# through it (2026-12-14). It is off unless the caller turns it on: `rngdetect screen --raster`,
# `screen_file(..., raster=True)`, or `set_raster(True)` before `extract`.
RASTER = False


def set_raster(on: bool) -> None:
    """Turn raster figure reading on or off for this process (image files and PDF images)."""
    global RASTER
    RASTER = bool(on)


# Differences and ratios of neighbouring spreadsheet columns (column_pairs.py). Kept in the environment,
# so the reader processes of a corpus run see it whichever way they are started.
_PAIRS_ENV = "RNGDETECT_COLUMN_PAIRS"


def set_column_pairs(on: bool) -> None:
    os.environ[_PAIRS_ENV] = "1" if on else "0"


def column_pairs() -> bool:
    return os.environ.get(_PAIRS_ENV) == "1"


def is_raster(path: str | Path) -> bool:
    return Path(path).suffix.lower() in _RASTER


def adapters_for(path: str | Path) -> list[Callable[[str], list[Sequence]]]:
    suf = Path(path).suffix.lower()
    if suf in _PDF:
        from . import pdf_vector
        return [lambda p: pdf_vector.extract(p, include_images=RASTER)]
    if suf in _SVG:
        from . import svg
        return [svg.extract]
    if suf in _RASTER:
        if not RASTER:
            return []
        from . import raster
        return [raster.extract]
    if suf in _TABULAR:
        from .. import config
        from . import tabular
        return [lambda p, raise_errors=False: tabular.extract(
            p, max_rows=config.SHEET_MAX_ROWS, max_row_seqs=config.ROW_SEQS_PER_FILE, raise_errors=raise_errors,
            column_pairs=column_pairs())]
    if suf in _XML:
        from . import fulltext_tables
        return [fulltext_tables.extract_xml]
    if suf in _HTML:
        from . import fulltext_tables
        return [fulltext_tables.extract_html]
    if suf in _DOCX:
        from . import docx_tables
        return [docx_tables.extract]
    if suf in _ARCHIVE:
        from . import archive
        return [archive.extract]
    return []


def extract(path: str | Path, raise_errors: bool = False) -> list[Sequence]:
    """`raise_errors`: let a file the tabular or Word reader cannot open raise instead of giving no
    sequences (archive.py records such members as 'reader failed')."""
    out: list[Sequence] = []
    suf = Path(path).suffix.lower()
    for fn in adapters_for(path):
        out.extend(fn(str(path), raise_errors=True) if raise_errors and suf in _TABULAR | _DOCX else fn(str(path)))
    return out


SPREADSHEET_READERS = ("openpyxl", "xlrd", "python_calamine")


def require_spreadsheet_readers() -> None:
    """Stop before a screen starts if a spreadsheet reader is not installed. Without python-calamine every
    workbook openpyxl rejects was recorded as a file error and skipped, which went unnoticed for weeks."""
    from importlib.util import find_spec
    missing = [m.replace("_", "-") for m in SPREADSHEET_READERS if find_spec(m) is None]
    if missing:
        raise SystemExit(f"error: spreadsheet reader not installed: {', '.join(missing)}. Some workbooks would be "
                         f"skipped. Install with: {sys.executable} -m pip install {' '.join(missing)}")
