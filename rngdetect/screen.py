"""Per-file screening pipeline and corpus runner."""

from __future__ import annotations

import hashlib
import json
import re
import time
import traceback
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import config
from .index.lookup import StreamIndex
from .match.ordered import charge, match_ordered, scan_streams
from .match.sorted_match import match_sorted
from .match.jitter import settle_jitter_blocks
from .match.scoring import corroborate
from .match.paired import MAX_OFFSET as PAIRED_MAX_OFFSET, MIN_POINTS as PAIRED_MIN_POINTS, match_paired
from .match.trend import match_trend_many
from .report.schema import Hit, hit_from_block, hit_from_paired, hit_from_sorted, hit_from_trend
from .sources import registry
from .sources import column_pairs
from .sources.model import Sequence

SORTED_MIN_POINTS = 12
SORTED_MAX_POINTS = 3000
SORTED_MAX_POINTS_UNORDERED = 1000   # bigger raster blob clouds are textures (histology, gels), not plotted samples
SORTED_MAX_OFFSET = 4000
PAIRED_MAX_POINTS = 400            # larger stroke/blob clouds in figures are textures, not plotted samples
PAIRED_CPU_MAX_OFFSET = 256        # the CPU scan is ~100x slower than the GPU one
FILE_TIMEOUT_S = 600
# CPU seconds per file for the native tier's coarse correlation scan (it tries every native stream,
# 13-74 s per rounded column). Past it, later columns get the native fingerprint lookup and order-free
# match only. No limit with the GPU or --deep.
NATIVE_COARSE_BUDGET_S = 120
_INDEX: StreamIndex | None = None


class _Timeout(BaseException):
    """Raised by the per-file alarm. Not an Exception, so the readers' and matchers' broad
    `except Exception` handlers cannot swallow it and leave the file running with no limit."""


def _index(path: Path | None) -> StreamIndex:
    """The loaded index, reloaded when a different directory is asked for."""
    global _INDEX
    if _INDEX is None or (path is not None and Path(path).resolve() != Path(_INDEX.path).resolve()):
        _INDEX = StreamIndex(path)
    return _INDEX


def _page_key(seq: Sequence) -> tuple:
    return (seq.provenance.file, seq.provenance.locator)


def _plausible(s: Sequence) -> bool:
    """Raster families flagged as text, cells or hatching are not plot markers; skip them."""
    return s.provenance.extra.get("plausible", True) is not False


ALL_MATCHERS = ("ordered", "sorted", "trend", "paired", "column-pairs")


def native_suffix(file: str) -> str:
    """Extension of the innermost file (`a.zip::b/x.dta` -> '.dta')."""
    return Path(str(file).split("::")[-1]).suffix.lower()


def native_stream_ids(index: StreamIndex, suffix: str) -> np.ndarray | None:
    """Streams of the generators native to a file type, or None when there are none in this index
    or they are the whole index (no smaller search to gain)."""
    prefixes = config.NATIVE_GENERATORS.get(suffix)
    if not prefixes:
        return None
    cache = index.__dict__.setdefault("_native_ids", {})       # per index: 32k spec names are not rebuilt per file
    if suffix not in cache:
        ids = np.array([i for i in range(index.n_streams) if index.spec(i).name.startswith(prefixes)], dtype=np.int64)
        cache[suffix] = ids if 0 < len(ids) < index.n_streams else None
    return cache[suffix]


def _native_pass(seqs, index, done, hits, seeds_by_page, matchers, deep, backend) -> set[int]:
    """Pass 1b: every sequence not yet explained, against only its file type's native generators, at
    every seed. Order-free matching covers every offset with the GPU or --deep and the first
    SORTED_MAX_OFFSET draws otherwise. Margin raised by NATIVE_EXTRA_BITS for the second family of
    tests. An ordered hit marks the sequence done; an order-free one does not (the later ordered and
    trend passes may still find a stronger match). Returns the sequences with an order-free hit."""
    from .match import evidence
    sorted_found: set[int] = set()
    base = evidence.MARGIN_BITS
    evidence.set_margin(base + config.NATIVE_EXTRA_BITS)
    limited = backend is None and not deep
    spent = 0.0
    no_coarse = np.empty(0, dtype=np.int64)
    try:
        for i, s in enumerate(seqs):
            if i in done:
                continue
            suf = native_suffix(s.provenance.file)
            ids = native_stream_ids(index, suf)
            if ids is None:
                continue
            found = []
            if s.ordered and "ordered" in matchers:
                t0 = time.time()
                coarse = no_coarse if limited and spent > NATIVE_COARSE_BUDGET_S else ids
                for b in charge(s, match_ordered(s, index, restrict_streams=ids, coarse_streams=coarse, backend=backend)):
                    found.append(hit_from_block(s, b, index))
                    seeds_by_page[_page_key(s)].add(index.seed(b.stream_id))
                spent += time.time() - t0
            was_ordered = bool(found)
            cap = SORTED_MAX_POINTS if s.ordered else SORTED_MAX_POINTS_UNORDERED
            if not found and s.provenance.axis != column_pairs.AXIS and "sorted" in matchers and SORTED_MIN_POINTS <= len(s) <= cap:
                full = deep or backend is not None          # every offset on the GPU; the CPU keeps the cap
                for h in match_sorted(s, index, stream_ids=ids, max_offset=None if full else SORTED_MAX_OFFSET,
                                      rel_resid=2e-3 if not s.ordered else 1e-4, backend=backend):
                    found.append(hit_from_sorted(s, h, index))
            for h in found:
                h.extra["native_tier"] = suf
            if found:
                hits.extend(found)
                (done if was_ordered else sorted_found).add(i)
    finally:
        evidence.set_margin(base)
    return sorted_found


def screen_sequences(seqs: list[Sequence], index: StreamIndex, deep: bool = False, gpu: bool = False,
                     matchers: tuple[str, ...] = ALL_MATCHERS, hits: list[Hit] | None = None) -> list[Hit]:
    """Run the matching logic over the sequences of one file. `matchers` selects the passes:
    'ordered' (fingerprints, coarse scan, known-seed scans), 'sorted' (order-free) and
    'trend' (polynomial trend plus noise) and 'paired' (x, y scatter points matched as pairs when
    drawing order is lost, e.g. raster images). 'column-pairs' acts earlier, in `screen_file`: the reader
    adds differences and ratios of neighbouring columns, which get the ordered passes only. Hits are appended to `hits` as they are found, so a
    caller that passes its own list still has them if the file's time limit ends the run."""
    seqs = [s for s in seqs if _plausible(s)]
    backend = None
    if gpu:
        from .match.gpu import get_backend
        backend = get_backend(index)
    hits = [] if hits is None else hits
    seeds_by_page: dict[tuple, set[int]] = defaultdict(set)
    done: set[int] = set()        # sequences already explained by a hit; later passes skip them

    short_ids = index.stream_ids_for_seeds(config.SHORTLIST_SEEDS)
    all_ids = np.arange(index.n_streams)
    coarse_ids = all_ids if deep else short_ids
    # pass 1: ordered fingerprint lookup (+ correlation scan for coarse values)
    for i, s in enumerate(seqs):
        if not s.ordered or "ordered" not in matchers:
            continue
        blocks = charge(s, match_ordered(s, index, coarse_streams=coarse_ids, backend=backend))
        for b in blocks:
            hits.append(hit_from_block(s, b, index))
            seeds_by_page[_page_key(s)].add(index.seed(b.stream_id))
        if blocks:
            done.add(i)

    # pass 1b: file-type native generators (config.NATIVE_GENERATORS), smaller search
    native_sorted = _native_pass(seqs, index, done, hits, seeds_by_page, matchers, deep, backend)

    # pass 2: known seeds on the same page -> exhaustive scan of those seeds' streams
    for i, s in enumerate(seqs):
        seeds = seeds_by_page.get(_page_key(s))
        if not seeds or i in done:
            continue
        ids = index.stream_ids_for_seeds(seeds)
        if s.ordered and "ordered" in matchers:
            for b in charge(s, scan_streams(s, index, ids, backend=backend)):
                hits.append(hit_from_block(s, b, index))
                done.add(i)
        if i not in done and i not in native_sorted and s.provenance.axis != column_pairs.AXIS and len(s) >= config.MIN_POINTS and "sorted" in matchers:
            for h in match_sorted(s, index, stream_ids=ids, rel_resid=2e-3 if not s.ordered else 1e-4, backend=backend):
                hits.append(hit_from_sorted(s, h, index))
                done.add(i)

    # pass 3: order-free matching on the shortlist seeds (all streams if deep)
    for i, s in enumerate(seqs):
        cap = SORTED_MAX_POINTS if s.ordered else SORTED_MAX_POINTS_UNORDERED
        if (i in done or i in native_sorted or not (SORTED_MIN_POINTS <= len(s) <= cap) or "sorted" not in matchers
                or s.provenance.axis == column_pairs.AXIS):
            continue
        rel = 2e-3 if not s.ordered else 1e-4
        for h in match_sorted(s, index, stream_ids=None if deep else short_ids,
                              max_offset=None if deep else SORTED_MAX_OFFSET, rel_resid=rel, backend=backend):
            hits.append(hit_from_sorted(s, h, index))
            done.add(i)

    # pass 4: trend plus noise, on ordered sequences nothing else explained. Every stream with
    # the GPU or --deep (one batched convolution per sequence), the shortlist seeds otherwise.
    if "trend" in matchers:
        trend_ids = all_ids if (gpu or deep) else short_ids
        todo = [i for i, s in enumerate(seqs) if i not in done and s.ordered and s.provenance.axis != column_pairs.AXIS]
        for k, h in match_trend_many([seqs[i] for i in todo], index, trend_ids, backend=backend):
            hits.append(hit_from_trend(seqs[todo[k]], h, index))
    # pass 5: paired (x, y) matching for scatter families without drawing order (raster images).
    # Tolerates missed and spurious markers; offsets limited to the first PAIRED_MAX_OFFSET draws.
    if "paired" in matchers:
        paired_ids = all_ids if deep else short_ids
        seen_fam: set = set()
        for i, s in enumerate(seqs):
            p = s.provenance
            key = (p.file, p.locator, p.family)
            if (s.ordered or p.axis != "x" or p.scope != "family" or s.covariate is None or key in seen_fam
                    or not (PAIRED_MIN_POINTS <= len(s) <= PAIRED_MAX_POINTS)
                    or any(seqs[j].provenance.family == p.family and seqs[j].provenance.locator == p.locator
                           and seqs[j].provenance.file == p.file for j in done)):
                continue
            seen_fam.add(key)
            for h in match_paired(s.values, s.covariate, s.precision, index, paired_ids,
                                  max_offset=PAIRED_MAX_OFFSET if backend is not None else PAIRED_CPU_MAX_OFFSET,
                                  backend=backend):
                hits.append(hit_from_paired(s, h, index, s.covariate))
                done.add(i)
    hits[:] = column_pairs.drop_explained(hits)
    settle_jitter_blocks(hits)
    corroborate(hits)
    return hits


def sequence_stats(seqs: list[Sequence]) -> dict:
    """Per source kind: marker families and how many non-jitter point clouds are big enough to
    carry evidence (order-free raster matches need roughly 30 points)."""
    out: dict[str, dict] = {}
    for s in seqs:
        k = s.provenance.source_kind
        d = out.setdefault(k, {"sequences": 0, "families": set(), "plausible_families": set(), "n_ge_8": 0,
                               "n_ge_20": 0, "n_ge_30": 0, "plausible_n_ge_30": 0, "max_n": 0})
        d["sequences"] += 1
        d["families"].add((s.provenance.locator, s.provenance.family))
        ok = _plausible(s)
        if ok:
            d["plausible_families"].add((s.provenance.locator, s.provenance.family))
        if s.role_hint == "jitter":
            continue
        d["plausible_n_ge_30"] += ok and len(s) >= 30
        n = len(s)
        d["max_n"] = max(d["max_n"], n)
        d["n_ge_8"] += n >= 8
        d["n_ge_20"] += n >= 20
        d["n_ge_30"] += n >= 30
    for d in out.values():
        d["families"] = len(d["families"])
        d["plausible_families"] = len(d["plausible_families"])
    return out


def screen_file(path: str | Path, index_dir: Path | None = None, deep: bool = False, gpu: bool = False,
                matchers: tuple[str, ...] = ALL_MATCHERS, raster: bool = False) -> dict:
    """`raster`: also read raster figures (image files, images embedded in PDFs). Off by default:
    see sources/registry.py."""
    from .provenance import now_iso, stamp
    t0 = time.time()
    path = str(path)
    result = {"file": path, "analysed_at": now_iso(), "n_sequences": 0, "hits": [], "error": None,
              "options": {"deep": bool(deep), "gpu": bool(gpu), "matchers": list(matchers), "raster": bool(raster)}}
    try:
        registry.set_raster(raster)
        registry.set_column_pairs("column-pairs" in matchers)
        index = _index(index_dir)
        result["provenance"] = stamp(str(index.path))
        from .sources import archive as _archive, raster as _raster, tabular as _tabular
        _raster.SKIPPED.clear()
        _tabular.ROWS_SKIPPED.clear()
        _archive.SKIPPED.clear()
        seqs = registry.extract(path)
        if _archive.SKIPPED:
            result["archive_members_skipped"] = [{"member": m, "reason": why} for m, why in _archive.SKIPPED]
        if _tabular.ROWS_SKIPPED:
            result["rows_skipped"] = sum(n for _, n in _tabular.ROWS_SKIPPED)
        if _raster.SKIPPED:
            skips: dict[str, int] = {}
            for _, why in _raster.SKIPPED:
                skips[why] = skips.get(why, 0) + 1
            result["images_skipped"] = skips
        result["n_sequences"] = len(seqs)
        result["source_kinds"] = sorted({s.provenance.source_kind for s in seqs})
        result["sequence_stats"] = sequence_stats(seqs)
        if path.lower().endswith(".pdf"):
            try:
                from .sources.pdf_vector import inventory
                result["inventory"] = inventory(path)
            except Exception as e:  # noqa: BLE001
                result["inventory"] = {"error": str(e)}
        hits: list[Hit] = []
        try:
            screen_sequences(seqs, index, deep=deep, gpu=gpu, matchers=tuple(matchers), hits=hits)
        except _Timeout:
            # keep what the earlier passes found; the later passes did not finish
            hits = column_pairs.drop_explained(hits)
            settle_jitter_blocks(hits)
            corroborate(hits)
            result["error"] = f"timeout after {FILE_TIMEOUT_S}s (hits are those found before it)"
        result["hits"] = [h.to_dict() for h in sorted(hits, key=lambda h: (h.tier, -h.n))]
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
    result.setdefault("provenance", stamp())
    result["seconds"] = round(time.time() - t0, 2)
    return result


def _safe_name(path: str) -> str:
    """Result file name: the input's basename plus a short hash of its full path. Files with the same
    name in different folders ("Study 1 Data.csv" under several papers) would otherwise share one
    result file, and all but the first would be skipped as already done."""
    h = hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:8]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(path).name)[:150] + "." + h


def _alarm(signum, frame):
    raise _Timeout()


def _worker(args):
    import signal
    path, out_dir, index_dir, deep, gpu, matchers, raster = args
    out = Path(out_dir) / (_safe_name(path) + ".json")
    if out.exists():
        return path, "skipped"
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(FILE_TIMEOUT_S)
    try:
        res = screen_file(path, index_dir, deep, gpu, matchers, raster)
    except _Timeout:
        from .provenance import now_iso, stamp
        res = {"file": path, "analysed_at": now_iso(), "n_sequences": None, "hits": [],
               "error": f"timeout after {FILE_TIMEOUT_S}s", "seconds": FILE_TIMEOUT_S,
               "provenance": stamp(),
               "options": {"deep": bool(deep), "gpu": bool(gpu), "matchers": list(matchers), "raster": bool(raster)}}
    finally:
        signal.alarm(0)
    tmp = out.with_name(out.name + ".tmp")          # a kill mid-write must not leave a cut file that
    tmp.write_text(json.dumps(res))                 # the next run takes for a finished result
    tmp.replace(out)
    best = min((h["tier"] for h in res["hits"]), default=None)
    return path, f"tier {best}" if best else ("error" if res["error"] else "clean")


def collect_paths(inputs: list[str], raster: bool = True, skipped: list[str] | None = None) -> list[str]:
    """Files to screen: each input file, and every supported file under each input folder.
    `raster=False` leaves out the image files of a folder (appended to `skipped` when given); a
    file named as an input is kept, and `screen_file` then reads no sequences from it."""
    paths: list[str] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.suffix.lower() not in registry.SUPPORTED or not q.is_file():
                    continue
                if not raster and registry.is_raster(q):
                    if skipped is not None:
                        skipped.append(str(q))
                    continue
                paths.append(str(q))
        elif p.is_file():
            paths.append(str(p))
    return paths


def _init_worker(nice: int, margin: float | None = None) -> None:
    import os
    if margin is not None:
        from .match import evidence
        evidence.set_margin(margin)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass


def auto_margin_bits(n_sequences: int) -> float:
    """The set-wide margin: 10 + log2(N) keeps the expected chance matches over N sequences near 2^-10."""
    import math
    return 10.0 + math.log2(max(int(n_sequences), 1))


def apply_set_margin(results: list[dict], bits: float) -> tuple[int, int]:
    """Apply a set-wide margin after screening at the per-sequence one. A hit's excess_bits does not depend
    on the margin, and a matcher accepts a hit when excess_bits >= margin (+ NATIVE_EXTRA_BITS in the
    file-type pass), so filtering afterwards keeps exactly the hits a run at `bits` accepts, except in
    rare cases where a weaker hit ended the search of a sequence early. Hits under the bar move to
    `hits_below_margin`, not deleted; hits from an earlier filtering are re-judged first, so a resumed run
    with a larger N stays right. Changes `results` in place; returns (hits kept, hits set aside)."""
    kept = aside = 0
    for res in results:
        allh = list(res.get("hits") or []) + list(res.pop("hits_below_margin", None) or [])
        need = lambda h: bits + (config.NATIVE_EXTRA_BITS if (h.get("extra") or {}).get("native_tier") else 0.0)
        res["hits"] = sorted((h for h in allh if h["excess_bits"] >= need(h)), key=lambda h: (h["tier"], -h["n"]))
        below = [h for h in allh if h["excess_bits"] < need(h)]
        if below:
            res["hits_below_margin"] = below
        res["margin"] = {"mode": "auto", "bits": round(bits, 3)}
        kept += len(res["hits"])
        aside += len(below)
    return kept, aside


def _apply_auto_margin(paths: list[str], out_dir: Path, log=print) -> dict:
    """Read this run's result files, set the margin from their total sequence count, rewrite them."""
    files = [out_dir / (_safe_name(p) + ".json") for p in paths]
    results = [(f, json.loads(f.read_text())) for f in files if f.exists()]
    n = sum(r.get("n_sequences") or 0 for _, r in results)
    unknown = sum(1 for _, r in results if r.get("n_sequences") is None)
    bits = auto_margin_bits(n)
    kept, aside = apply_set_margin([r for _, r in results], bits)
    for f, r in results:
        r["margin"]["n_sequences_total"] = n
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(r))
        tmp.replace(f)
    summary = {"mode": "auto", "bits": round(bits, 3), "n_sequences_total": n, "n_files": len(results),
               "files_with_unknown_count": unknown, "hits_kept": kept, "hits_below_margin": aside}
    (out_dir / "margin.json").write_text(json.dumps(summary, indent=1))
    log(f"auto margin: {n:,} sequences in {len(results)} files -> 10 + log2(N) = {bits:.1f} bits; "
        f"kept {kept} hits, set aside {aside} (in each file's hits_below_margin)"
        + (f"; {unknown} timed-out file(s) not counted" if unknown else ""))
    return summary


def screen_paths(inputs: list[str], out_dir: str | Path, jobs: int = 8, index_dir: Path | None = None,
                 deep: bool = False, nice: int = 10, gpu: bool = False, log=print,
                 matchers: tuple[str, ...] = ALL_MATCHERS, margin: float | str | None = None,
                 raster: bool = False) -> None:
    """`margin`: evidence margin in bits (default evidence.MARGIN_BITS = 10, per sequence). For a set
    with N sequences, 10 + log2(N) keeps the expected chance matches over the whole set near 2^-10;
    "auto" screens at 10 bits and then applies 10 + log2(N) with N counted over the run's files."""
    auto = margin == "auto"
    if auto:
        margin = None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images: list[str] = []
    paths = collect_paths(inputs, raster=raster, skipped=images)
    if images:
        log(f"raster figures are off: {len(images)} image files not screened, and images inside PDFs are not read "
            "(--raster turns them on)")
    log(f"{len(paths)} files -> {out_dir} with {jobs} workers" + (" (GPU)" if gpu else "") + (" (deep)" if deep else "")
        + (" (raster figures on)" if raster else "")
        + (f", margin {margin} bits" if margin is not None else "")
        + (", margin auto (hits below 10 + log2(N) are set aside at the end)" if auto else ""))
    t0 = time.time()
    tasks = [(p, str(out_dir), index_dir, deep, gpu, tuple(matchers), bool(raster)) for p in paths]
    counts: dict[str, int] = defaultdict(int)
    from .match import evidence
    margin_before = evidence.MARGIN_BITS
    if jobs <= 1:
        _init_worker(nice, margin)          # runs in this process: the margin is put back below
        it = map(_worker, tasks)
    else:
        if gpu:   # CUDA cannot be used in forked children
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(jobs, initializer=_init_worker, initargs=(nice, margin))
        else:
            pool = Pool(jobs, initializer=_init_worker, initargs=(nice, margin))
        it = pool.imap_unordered(_worker, tasks, chunksize=1)
    for k, (path, status) in enumerate(it, 1):
        counts[status] += 1
        if status.startswith("tier"):
            log(f"  HIT {status}: {path}")
        if k % 50 == 0 or k == len(paths):
            log(f"[{time.time() - t0:7.1f}s] {k}/{len(paths)} " + ", ".join(f"{s}={c}" for s, c in sorted(counts.items())))
    if jobs > 1:
        pool.close()
        pool.join()
    else:
        evidence.set_margin(margin_before)
    if auto:
        _apply_auto_margin(paths, out_dir, log=log)
