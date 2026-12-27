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
from .europepmc import AXIS_ORDER, _W, prepare_sequence, run_units
from .pmc_sheets import FILE_TIMEOUT, SEQ_MAX_VALUES, UNIT_SEQS_MAX, UNIT_VALUES_MAX, extract_isolated

SET_MARGIN = 30.0            # 10 + log2(1e6 sequences): the default for a set of a few thousand files
MAX_FILE_BYTES = 1_000_000_000   # delimited text is read only up to config.SHEET_MAX_ROWS rows, so big files are fine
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
                               max_row_seqs=config.ROW_SEQS_PER_FILE, column_pairs=registry.column_pairs())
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


def _listed_with_sizes(out_dir: Path, roots: list[Path], exts: set[str] | None) -> list[tuple[str, Path, int]]:
    """list_files plus sizes, cached in <out>/file_lists/ (walking a large set on a busy disk takes an
    hour; size tiers and restarts reuse the walk). Delete the cache file to see newly added files.

    The cache is JSON lines, one [paper, path, bytes] per line, because file names unpacked from
    archives can hold tabs and newlines. A cache in the earlier tab-separated format (.tsv) is read
    with `_read_tsv_cache`, which rejoins such rows, and rewritten as JSON lines."""
    import hashlib
    import json
    key = json.dumps([[str(Path(r).resolve()) for r in roots], sorted(exts or extensions())])
    stem = out_dir / "file_lists" / hashlib.sha1(key.encode()).hexdigest()[:16]
    cache, legacy = stem.with_suffix(".jsonl"), stem.with_suffix(".tsv")
    if cache.exists():
        with open(cache, encoding="utf-8", newline="") as fh:
            return [(p, Path(f), int(n)) for p, f, n in map(json.loads, fh)]
    if legacy.exists():
        out = _read_tsv_cache(legacy)
    else:
        out = [(p, f, f.stat().st_size) for p, f in list_files(roots, exts)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(json.dumps([p, str(f), n], ensure_ascii=False) + "\n" for p, f, n in out)
    tmp.replace(cache)
    return out


def _read_tsv_cache(path: Path) -> list[tuple[str, Path, int]]:
    """Rows of a tab-separated list cache, `paper<TAB>path<TAB>bytes`, where a path may itself hold
    tabs or newlines: a row runs from a line that starts `paper<TAB>/` to the next `<TAB>bytes` that
    ends a line followed by such a start (or the end of the file)."""
    import re
    row = re.compile(r"([^\t\n/]+)\t(/.*?)\t(\d+)\n(?=[^\t\n/]+\t/|\Z)", re.S)
    with open(path, encoding="utf-8", newline="") as fh:   # keep a "\r" inside a name
        text = fh.read()
    out, pos = [], 0
    for m in row.finditer(text):
        if m.start() != pos:
            raise ValueError(f"{path}: unreadable row at byte {pos}")
        out.append((m.group(1), Path(m.group(2)), int(m.group(3))))
        pos = m.end()
    if pos != len(text):
        raise ValueError(f"{path}: unreadable row at byte {pos}")
    return out


def parse_file(task: tuple) -> dict:
    """Sequences of one file worth matching, with their GPU query preparations (a CPU worker). With a
    sixth task element true, the result also has "all": every extracted sequence (full values,
    provenance, calibration, whether it was matched), for saving (`pmc_pdfs` values files)."""
    name, paper, path, max_rows, timeout, *rest = task
    keep_all = bool(rest[0]) if rest else False
    index = _W["index"]
    t0 = time.time()
    f = Path(path)
    st = {"shard": name, "paper": paper, "file": str(f), "articles": 1, "files": 0, "bytes": 0, "sequences": 0,
          "eligible": 0, "coarse": 0, "by_kind": {}, "errors": []}
    seqs: list[tuple] = []
    all_seqs: list[dict] = []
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
            n_rows = n_values = 0
            for s in sorted(found, key=lambda q: AXIS_ORDER.get(q.provenance.axis, 0)):          # columns first
                st["sequences"] += 1
                keep = keep_all and s.provenance.axis != "column-pair"      # derived values are not the file's own
                if keep:
                    cal = s.calibration
                    all_seqs.append({"values": s.values, "precision": s.precision,
                                     "provenance": s.provenance.to_dict(), "role_hint": s.role_hint,
                                     "calibration": None if cal is None else [cal.a, cal.b],
                                     "covariate_label": s.covariate_label, "matched": False})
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
                # the same per-sequence and per-unit value caps as pmc_sheets.parse_sheet_shard: the
                # sequences are pickled to the main process and on to a verify worker
                if len(s.values) > SEQ_MAX_VALUES:
                    s.values = s.values[:SEQ_MAX_VALUES]
                    st["seqs_truncated"] = st.get("seqs_truncated", 0) + 1
                if n_values + len(s.values) > UNIT_VALUES_MAX:
                    st["values_skipped_budget"] = st.get("values_skipped_budget", 0) + len(s.values)
                    continue
                prep = prepare_sequence(s.values, s.precision, index, s.provenance.axis)
                if prep is None:
                    continue
                st["eligible"] += 1
                st["coarse"] += prep[2]
                if keep:
                    all_seqs[-1]["matched"] = True
                prov = s.provenance.to_dict()
                ex = dict(prov.get("extra") or {})
                ex.update({"pmcid": paper, "paper": paper, "file": str(f), "role_hint": s.role_hint,
                           "sheet": (prov.get("locator") or "").removeprefix("sheet ") or None})
                prov["extra"] = ex
                n_values += len(s.values)
                seqs.append((0, s.values, s.precision, prov, prep[0], prep[1]))
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    st["parse_seconds"] = round(time.time() - t0, 2)
    out = {"shard": name, "stats": st, "seqs": seqs}
    if keep_all:
        out["all"] = all_seqs
    return out


def run(out_dir: Path, roots: list[Path], jobs: int | None = None, index_dir: Path | None = None,
        margin: float = SET_MARGIN, gpu: bool = True, nice: int = 10, max_rows: int = config.SHEET_MAX_ROWS,
        timeout: int = FILE_TIMEOUT, exts: set[str] | None = None, min_bytes: int = 0,
        max_bytes: int | None = None, cache_list: bool = False, log=print,
        done_from: list[Path] | None = None) -> dict:
    from ..screen import _safe_name
    roots = [Path(r) for r in roots]
    sized = (_listed_with_sizes(Path(out_dir), roots, exts) if cache_list
             else [(p, f, f.stat().st_size) for p, f in list_files(roots, exts)])
    sized = [(p, f, n) for p, f, n in sized if n >= min_bytes and (max_bytes is None or n < max_bytes)]
    sized.sort(key=lambda t: -t[2])                                     # largest first: shorter tail
    files = [(p, f) for p, f, _ in sized]
    units = [(_safe_name(str(f)), (_safe_name(str(f)), paper, str(f), max_rows, timeout)) for paper, f in files]
    info = {"corpus": [str(r) for r in roots], "source": "file set", "n_files": len(units),
            "n_papers": len({p for p, _ in files}), "max_rows": max_rows, "file_timeout": timeout,
            "exts": sorted(exts) if exts else None, "min_bytes": min_bytes, "max_bytes": max_bytes,
            "column_pairs": registry.column_pairs()}
    return run_units(Path(out_dir), units, parse_file, "files", info, jobs=jobs, index_dir=index_dir,
                     margin=margin, gpu=gpu, nice=nice, log=log, done_from=done_from)
