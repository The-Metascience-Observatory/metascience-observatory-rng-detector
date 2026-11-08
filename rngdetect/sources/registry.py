"""Map a file to the adapters that can read it."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .model import Sequence

_PDF = {".pdf"}
_SVG = {".svg"}
_RASTER = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
_TABULAR = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".txt"}

SUPPORTED = _PDF | _SVG | _RASTER | _TABULAR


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
        from . import tabular
        return [tabular.extract]
    return []


def extract(path: str | Path) -> list[Sequence]:
    out: list[Sequence] = []
    for fn in adapters_for(path):
        out.extend(fn(str(path)))
    return out
