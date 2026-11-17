"""Tables in Word documents (.docx; .doc after a headless LibreOffice conversion).

Supplementary materials and data appendices are often Word files. Every top-level table becomes a
grid of cell texts and goes through `jats_tables.grid_sequences`, so numbers are parsed exactly as
in the XML, HTML and PDF table readers (leading number, ±, CI, %, unicode minus).

Only table cells are read; body text, embedded charts and images are not. Word lock files
(`~$name.docx`) and macOS resource forks (`._name.docx`) are not documents and give nothing.

.doc: converted with `soffice --headless --convert-to docx` into a private temporary folder, with
its own LibreOffice profile so a running desktop LibreOffice is not disturbed. Macros are not run
by a conversion. Without LibreOffice a .doc gives no sequences.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from .jats_tables import Grid, grid_sequences
from .model import Sequence

DOC_CONVERT_TIMEOUT_S = 90
MAX_TABLES = 2000


def _junk(path: Path) -> bool:
    return path.name.startswith(("~$", "._"))


def grids(path: str | Path) -> list[Grid]:
    import docx
    doc = docx.Document(str(path))
    out: list[Grid] = []
    for k, t in enumerate(doc.tables[:MAX_TABLES], 1):
        cells: list[list[str]] = []
        # python-docx returns a merged cell once per grid position it covers, so its text would be
        # read again in every spanned row and column. Only the first position keeps the text. The
        # elements are kept in `seen` so their ids stay unique while the table is read.
        seen: dict[int, object] = {}
        for row in t.rows:
            try:
                texts = []
                for c in row.cells:
                    first = id(c._tc) not in seen
                    seen[id(c._tc)] = c._tc
                    texts.append(" ".join(c.text.split()) if first else "")
                cells.append(texts)
            except Exception:  # noqa: BLE001 -- a malformed row must not hide the rest of the table
                continue
        if not cells:
            continue
        width = max(len(r) for r in cells)
        cells = [r + [""] * (width - len(r)) for r in cells]
        out.append(Grid(cells, 0, f"table {k}", f"table{k}", ""))
    return out


def _sequences(docx_path: Path, report_as: str) -> list[Sequence]:
    out: list[Sequence] = []
    for g in grids(docx_path):
        out.extend(grid_sequences(g, report_as, {"table_id": g.table_id}))
    for s in out:
        s.provenance.source_kind = "docx_table"
    return out


def extract(path: str | Path, raise_errors: bool = False) -> list[Sequence]:
    """Like the other readers, a file that cannot be opened gives no sequences unless `raise_errors`."""
    path = Path(path)
    if _junk(path):
        return []
    try:
        return _extract(path)
    except Exception:
        if raise_errors:
            raise
        return []


def _extract(path: Path) -> list[Sequence]:
    if path.suffix.lower() == ".docx":
        return _sequences(path, str(path))
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        return []
    with tempfile.TemporaryDirectory(prefix="rngdetect_doc_") as tmp:
        try:
            subprocess.run([soffice, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--norestore",
                            "--convert-to", "docx", "--outdir", tmp, str(path)],
                           capture_output=True, timeout=DOC_CONVERT_TIMEOUT_S, check=False)
        except (subprocess.TimeoutExpired, OSError):
            return []
        conv = Path(tmp) / (path.stem + ".docx")
        return _sequences(conv, str(path)) if conv.is_file() else []
