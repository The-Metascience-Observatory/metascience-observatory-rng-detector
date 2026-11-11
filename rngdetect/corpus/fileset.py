"""The data and table files of a folder of paper folders (an author set), through the corpus pipeline.

`rngdetect screen` runs every matcher on each file and, with --deep, takes about a second per
sequence. A set whose spreadsheets hold hundreds of thousands of columns and rows would take days.
This runner sends the same sequences through `europepmc.run_units` instead: GPU fingerprint
lookup and the fused coarse scan against every indexed stream, then exact float64 verification.

It covers ordered data: columns and rows of spreadsheets and data files, tables in XML, HTML,
Word and PDF text, and vector plot markers in drawing order. Order-free and paired matching
(raster plots, values sorted before plotting) stay with `rngdetect screen`, so embedded images
are not read here.

Each ROOT is a folder whose immediate subfolders are papers (a workbench project, or the
`archives/` folder written by scripts/set_prepare.py). Files directly in ROOT are the set's own
bookkeeping and are skipped, as is anything under a `forensic_review*` folder.

One unit per file, named like `screen`'s results (basename plus a hash of the path), so a rerun
only screens files that are new. Output: <out>/files/<unit>.jsonl|.stats.json|.done and
<out>/run.json, as for the other corpus runs; each hit's context carries `paper` (the paper folder's
name, also under `pmcid` for the shared report code) and `file`.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

from .. import config
from ..sources import registry
from .europepmc import _W, max_excess_bits, run_units
from .pmc_sheets import FILE_TIMEOUT, UNIT_SEQS_MAX, extract_isolated

SET_MARGIN = 30.0            # 10 + log2(1e6 sequences): the default for a set of a few thousand files
MAX_FILE_BYTES = 1_000_000_000   # rows read are capped (config.SHEET_MAX_ROWS), so big delimited files are fine
SKIP_KINDS = {"raster", "pdf_image"}      # unordered marker clouds: `rngdetect screen` handles those


def extensions() -> set[str]:
    """Everything the registry reads except stand-alone images (raster plots are order-free) and
    archives: scripts/set_prepare.py unpacks those, so each member is its own resumable unit."""
    return set(registry.SUPPORTED) - set(registry._RASTER) - set(getattr(registry, "_ARCHIVE", ()))


def _extract(path, max_rows, engine):
    """Sequences of one file (runs in the forked child of `extract_isolated`)."""
    suf = Path(path).suffix.lower()
    if suf in registry._TABULAR:
        from ..sources import tabular
        return tabular.extract(path, max_rows=max_rows, raise_errors=True, engine=engine,
                               max_row_seqs=config.ROW_SEQS_PER_FILE)
    if suf in getattr(registry, "_DOCX", ()):
        from ..sources import docx_tables
        return docx_tables.extract(path, raise_errors=True)
    if suf in registry._PDF:
        from ..sources import pdf_vector
        seqs = pdf_vector.extract(path, include_images=False)
    else:
        seqs = registry.extract(path)
    return [s for s in seqs if s.provenance.source_kind not in SKIP_KINDS]


def list_files(roots: list[Path], exts: set[str] | None = None) -> list[tuple[str, Path]]:
    """(paper folder name, file) for every readable file below the papers of each root."""
    exts = exts or extensions()
    out = []
    for root in roots:
        root = Path(root)
        for paper in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            for f in sorted(paper.rglob("*")):
                rel = f.relative_to(paper).parts
                if any(part.startswith("forensic_review") for part in rel) or f.name.startswith("."):
                    continue
                if f.suffix.lower() in exts and f.is_file() and not f.is_symlink():
                    out.append((paper.name, f))
    return out


def parse_file(task: tuple) -> dict:
    """Sequences of one file worth matching, with their GPU query preparations (a CPU worker)."""
    name, paper, path, max_rows, timeout = task
    from ..index.gpu_lookup import prepare as fp_prepare
    from ..index.lookup import StreamIndex
    from ..match import evidence
    from ..match.gpu_fused import FusedCorrelation
    from ..match.ordered import COARSE_FRACTION, clip_mask
    index = _W["index"]
    t0 = time.time()
    f = Path(path)
    st = {"shard": name, "paper": paper, "file": str(f), "articles": 1, "files": 0, "bytes": 0, "sequences": 0,
          "eligible": 0, "coarse": 0, "by_kind": {}, "errors": []}
    seqs: list[tuple] = []
    try:
        size = f.stat().st_size
        st["bytes"] = size
        if size > MAX_FILE_BYTES:
            st["skipped"] = f"over {MAX_FILE_BYTES // 1_000_000} MB"
        else:
            st["files"] = 1
            found, err = extract_isolated(f, max_rows, timeout, extract_fn=_extract)
            if err is not None:
                st["errors"].append(err[:300])
                st["file_error"] = err[:300]
            n_rows = 0
            for s in sorted(found, key=lambda q: q.provenance.axis == "row"):          # columns first
                st["sequences"] += 1
                kind = s.provenance.source_kind
                st["by_kind"][kind] = st["by_kind"].get(kind, 0) + 1
                if s.provenance.axis == "row":
                    n_rows += 1
                    if n_rows > config.ROW_SEQS_PER_FILE:
                        st["rows_skipped"] = st.get("rows_skipped", 0) + 1
                        continue
                if len(seqs) >= UNIT_SEQS_MAX:
                    st["seqs_skipped_budget"] = st.get("seqs_skipped_budget", 0) + 1
                    continue
                if max_excess_bits(s.values, s.precision, index.n_streams, index.raw_length) < evidence.MARGIN_BITS:
                    continue
                st["eligible"] += 1
                coarse = StreamIndex.usable_fraction(s.values, s.precision) < COARSE_FRACTION
                st["coarse"] += coarse
                prov = s.provenance.to_dict()
                ex = dict(prov.get("extra") or {})
                ex.update({"pmcid": paper, "paper": paper, "file": str(f),
                           "sheet": (prov.get("locator") or "").removeprefix("sheet ") or None})
                prov["extra"] = ex
                seqs.append((0, s.values, s.precision, prov, fp_prepare(s.values, s.precision),
                             FusedCorrelation.prepare(s.values, s.precision, clip_mask) if coarse else None))
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    st["parse_seconds"] = round(time.time() - t0, 2)
    return {"shard": name, "stats": st, "seqs": seqs}


def run(out_dir: Path, roots: list[Path], jobs: int | None = None, index_dir: Path | None = None,
        margin: float = SET_MARGIN, gpu: bool = True, nice: int = 10, max_rows: int = config.SHEET_MAX_ROWS,
        timeout: int = FILE_TIMEOUT, exts: set[str] | None = None, log=print) -> dict:
    from ..screen import _safe_name
    files = list_files([Path(r) for r in roots], exts)
    units = [(_safe_name(str(f)), (_safe_name(str(f)), paper, str(f), max_rows, timeout)) for paper, f in files]
    units.sort(key=lambda u: -Path(u[1][2]).stat().st_size)            # largest first: shorter tail
    info = {"corpus": [str(r) for r in roots], "source": "file set", "n_files": len(units),
            "n_papers": len({p for p, _ in files}), "max_rows": max_rows, "file_timeout": timeout,
            "exts": sorted(exts) if exts else None}
    return run_units(Path(out_dir), units, parse_file, "files", info, jobs=jobs, index_dir=index_dir,
                     margin=margin, gpu=gpu, nice=nice, log=log)
