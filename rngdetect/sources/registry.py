"""Map a file to the adapters that can read it."""

from __future__ import annotations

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


def adapters_for(path: str | Path) -> list[Callable[[str], list[Sequence]]]:
    suf = Path(path).suffix.lower()
    if suf in _PDF:
        from . import pdf_vector
        return [pdf_vector.extract]
    if suf in _SVG:
        from . import svg
        return [svg.extract]
    if suf in _RASTER:
        from . import raster
        return [raster.extract]
    if suf in _TABULAR:
        from .. import config
        from . import tabular
        return [lambda p, raise_errors=False: tabular.extract(
            p, max_rows=config.SHEET_MAX_ROWS, max_row_seqs=config.ROW_SEQS_PER_FILE, raise_errors=raise_errors)]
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
