"""Screen the tables of a local Europe PMC JATS dump (gzipped shards of <article> elements).

Layout of one run:
    <out>/run.json                       options, margin, index, code provenance
    <out>/tables/<shard>.jsonl           one hit per line (rngdetect Hit + pmcid/table context)
    <out>/tables/<shard>.stats.json      articles, tables, sequences, eligible, seconds
    <out>/tables/<shard>.done            marker: the shard is finished (resume skips it)
    <out>/manifest/<shard>.jsonl         supplement and PDF links per article (for later phases)

Three stages per shard, pipelined across shards:
1. CPU worker (`parse_shard`): parse the shard, extract table sequences, drop those that cannot
   reach the evidence bar even with a perfect match, and prepare each remaining sequence's
   fingerprint key ranges and, for coarse sequences, its correlation-scan prefix and sliding windows
   (for blocks that start further down). Runs of values coarser than the rest of a column are
   prepared separately at their own precision.
2. Main process, which owns the GPU: stage A fingerprint lookup for every sequence
   (index/gpu_lookup.py, identical candidates to StreamIndex.query, ~0.05 ms per sequence) and the
   coarse correlation scan for coarse sequences (match/gpu_fused.py, every window of every
   indexed stream, ~0.7 ms per leading prefix, less per sliding window). Coarse means fewer than half the 4-windows can be
   fingerprinted, the same rule as `match_ordered`.
3. CPU worker (`verify_shard`): exact float64 verification and block growth of the candidates
   (`verify_candidate`), then a full scan of a matched seed's streams for the other columns of the
   same article.

This reproduces `match_ordered` + the known-seed pass of `screen_sequences`, with the correlation
scan widened from the shortlist seeds to every indexed stream. Trend-plus-noise matching is not run
on tables: it costs ~25x more per sequence and table columns rarely carry a fitted trend.
"""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import os
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import numpy as np

DEFAULT_CORPUS = Path("/media/dan/data/metascience_datasets/datasets/europepmc_oa_fulltext-xml_2026-07-25")
CORPUS_MARGIN = 36.0          # ~10 + log2(4e7 sequences): <~1/1000 expected chance hits corpus-wide
GPU_BATCH = 4096              # sequences per GPU call

_W: dict = {}                 # per-worker state

# A device fault (illegal address, Xid 13) leaves the process's CUDA context unusable: every later
# GPU call fails. The runner then stops queuing work, lets in-flight verification finish, and raises
# GpuFault; the CLI exits with GPU_FAULT_EXIT so its systemd unit restarts it (RestartForceExitStatus)
# and resume picks up the unfinished units on a fresh context. A unit that has faulted
# GPU_FAULT_LIMIT times is then screened without the GPU (CPU fingerprint lookup, no coarse scan) and
# flagged `coarse_scan_skipped` in its stats, so one bad unit cannot stall the run.
GPU_FAULT_EXIT = 75
GPU_FAULT_LIMIT = 2


class WorkerLost(RuntimeError):
    """A pool worker died while holding a unit. The run stops instead of waiting for a result that
    will never come; finished units are kept."""


class GpuFault(RuntimeError):
    pass


def _is_device_fault(e: BaseException) -> bool:
    t = f"{type(e).__name__}: {e}"
    return "AcceleratorError" in t or "CUDA error" in t or "cudaError" in t


def iter_articles(path: Path):
    """Yield each top-level <article> element of a shard (.xml or .xml.gz), streaming. The element is
    cleared when the generator advances, so use or copy it first."""
    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        stack = []
        for event, node in ET.iterparse(stream, events=("start", "end")):
            if event == "start":
                stack.append(node)
                continue
            if local(node.tag) == "article" and not any(local(p.tag) == "article" for p in stack[:-1]):
                yield node
                if len(stack) > 1:
                    stack[-2].remove(node)
                node.clear()
            stack.pop()


_iter_articles = iter_articles


# Prefixes the dump uses; registered so a serialised article keeps `xlink:href`
# rather than ElementTree's generated `ns0:href`.
_XML_PREFIXES = {
    "xlink": "http://www.w3.org/1999/xlink",
    "mml": "http://www.w3.org/1998/Math/MathML",
    "xsi": "http://www.w3.org/2001/XMLSchema-instance",
    "ali": "http://www.niso.org/schemas/ali/1.0/",
}


def _norm_pmcid(p: str) -> str:
    p = str(p).strip().upper()
    return p if p.startswith("PMC") else "PMC" + p


def extract_articles(shard_path: Path, pmcids) -> dict[str, bytes]:
    """The wanted top-level `<article>` elements of one shard, serialised as they stand.

    Each value is a complete UTF-8 XML document (declaration + `<article>`), written from the
    parsed element with no text repair: the dump's double-encoded characters are a fact about
    the source that a reviewer should see in the file, not something to hide in the copy. The
    whole shard is streamed once (`iter_articles` clears each article after it is yielded), so
    the serialisation happens inside the loop."""
    from ..sources.jats_tables import _ids
    for prefix, uri in _XML_PREFIXES.items():
        ET.register_namespace(prefix, uri)
    want = {_norm_pmcid(p) for p in pmcids}
    out: dict[str, bytes] = {}
    if not want:
        return out
    for art in _iter_articles(Path(shard_path)):
        pmcid, _, _ = _ids(art)
        if pmcid in want and pmcid not in out:
            out[pmcid] = ET.tostring(art, encoding="utf-8", xml_declaration=True)
            if len(out) == len(want):
                break
    return out


# Order in which a file's sequences use up its unit's limits: columns, then rows, then column pairs.
AXIS_ORDER = {"row": 1, "column-pair": 2}
LEADING_ONLY = frozenset(AXIS_ORDER)     # no sliding windows or coarse runs (`prepare_sequence`)


def max_excess_bits(values: np.ndarray, precision: float, n_streams: int, L: int) -> float:
    """Upper bound on a match's excess evidence: a perfect fit of every point, the smallest search."""
    from ..match.affine import tolerance
    from ..match.evidence import ordered_bits, search_bits
    tol = tolerance(precision, float(np.ptp(values)) or 1.0)
    return ordered_bits(values, tol, len(values)) - search_bits(n_streams, L, 1)


class Scan(NamedTuple):
    """What the GPU stage tries on one sequence besides its fingerprints: the leading values and the
    sliding windows of a coarse sequence, and the same for each run of coarser values in it."""
    lead: tuple | None                 # FusedCorrelation.prepare
    windows: tuple | None              # FusedCorrelation.prepare_windows
    runs: list                         # (start, end, precision, fingerprint keys, lead, windows)


def prepare_sequence(values: np.ndarray, precision: float, index, axis: str = "column"):
    """The GPU query preparations of one sequence, for the three parse stages: (fingerprint key ranges,
    `Scan` or None, coarse). None when even a perfect match of every point could not
    reach the evidence bar, so the sequence is not worth matching. Coarse (fewer than half the 4-windows
    can be fingerprinted, the rule of `match_ordered`) sequences get the correlation scan. Runs of values
    coarser than the rest of the column (`ordered.coarse_runs`) are prepared on their own as well. Sheet
    and table rows (`axis` 'row') get the leading values only: a row crosses variables with their own
    units and decimals, and windows over rows were 70% of the added GPU time (2026-12-24). Column pairs too:
    there are many of them, and noise added to a column normally starts at its top (one file of pairs took
    59 s of GPU with windows, 2026-12-27)."""
    from ..index.gpu_lookup import prepare_fraction
    from ..match import evidence
    from ..match.evidence import search_bits
    from ..match.gpu_fused import FusedCorrelation
    from ..match.ordered import COARSE_FRACTION, clip_mask, coarse_runs
    NS, L = index.n_streams, index.raw_length
    if max_excess_bits(values, precision, NS, L) < evidence.MARGIN_BITS:
        return None
    scan_bits = search_bits(NS, L, 1)

    def part(v, prec):
        fp, usable = prepare_fraction(v, prec)
        if usable >= COARSE_FRACTION:
            return fp, None, None, False
        return (fp, FusedCorrelation.prepare(v, prec, clip_mask),
                None if axis in LEADING_ONLY else
                FusedCorrelation.prepare_windows(v, prec, clip_mask, scan_bits + evidence.MARGIN_BITS, scan_bits), True)

    fp, lead, windows, coarse = part(values, precision)
    runs = []
    for p, q, prec in coarse_runs(values, precision) if axis not in LEADING_ONLY else ():
        v = values[p:q]
        if np.ptp(v) > 0 and max_excess_bits(v, prec, NS, L) >= evidence.MARGIN_BITS:
            runs.append((p, q, prec, *part(v, prec)[:3]))
    scan = Scan(lead, windows, runs) if lead is not None or windows is not None or runs else None
    return fp, scan, coarse


def _init(index_dir: str | None, margin: float, nice: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
    from ..index.lookup import StreamIndex
    from ..match import evidence
    evidence.set_margin(margin)
    _W["index"] = StreamIndex(Path(index_dir) if index_dir else None)


def _hit_record(hit, seq, shard: str) -> dict:
    d = hit.to_dict()
    ex = seq.provenance.extra
    d["context"] = {"pmcid": ex.get("pmcid"), "shard": shard, "table_id": ex.get("table_id"),
                    "table_label": ex.get("table_label"), "caption": ex.get("caption"),
                    "col": ex.get("col"), "row": ex.get("row"), "part": ex.get("part"), "rows": ex.get("rows")}
    for k in ("file", "sheet", "cells", "paper", "pdf_md5", "artefact",   # sheets, file sets, PDFs (corpus/pmc_pdfs.py)
              "arxiv_id", "sha256", "env", "line", "plot_kind"):           # arXiv source (corpus/arxiv_src.py)
        if ex.get(k) is not None:
            d["context"][k] = ex[k]
    return d


def _shard_name(path) -> str:
    return Path(path).name.replace(".xml.gz", "")


# ------------------------------------------------------------------ stage 1 (CPU worker)
def parse_shard(task: tuple) -> dict:
    """Sequences of one shard worth matching, with their GPU query preparations."""
    path, out_dir, max_articles = task
    from ..sources.jats_tables import extract_article
    index = _W["index"]
    shard = _shard_name(path)
    t0 = time.time()
    st = {"shard": shard, "articles": 0, "with_tables": 0, "tables": 0, "sequences": 0, "eligible": 0,
          "coarse": 0, "article_errors": 0, "len_hist": {}, "eligible_len_hist": {}}
    seqs: list[tuple] = []        # (article no, values, precision, provenance dict, fp prep, corr prep)
    man = []
    try:
        for k, art in enumerate(_iter_articles(Path(path))):
            if max_articles and k >= max_articles:
                break
            r = extract_article(art, shard)
            st["articles"] += 1
            st["tables"] += r.n_tables
            st["with_tables"] += r.n_tables > 0
            st["article_errors"] += r.error is not None
            if r.links or r.pmcid:
                man.append({"pmcid": r.pmcid, "pmcid_ver": r.pmcid_ver, "year": r.year,
                            "n_tables": r.n_tables, "links": r.links})
            for s in r.sequences:
                st["sequences"] += 1
                b = str(min(len(s) // 10 * 10, 100))
                st["len_hist"][b] = st["len_hist"].get(b, 0) + 1
                prep = prepare_sequence(s.values, s.precision, index, s.provenance.axis)
                if prep is None:
                    continue
                st["eligible"] += 1
                st["eligible_len_hist"][b] = st["eligible_len_hist"].get(b, 0) + 1
                st["coarse"] += prep[2]
                seqs.append((k, s.values, s.precision, s.provenance.to_dict(), prep[0], prep[1]))
        mdir = Path(out_dir) / "manifest"
        mdir.mkdir(parents=True, exist_ok=True)
        with open(mdir / f"{shard}.jsonl.tmp", "w") as f:
            for m in man:
                f.write(json.dumps(m) + "\n")
        os.replace(mdir / f"{shard}.jsonl.tmp", mdir / f"{shard}.jsonl")
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    st["parse_seconds"] = round(time.time() - t0, 2)
    return {"shard": shard, "stats": st, "seqs": seqs}


# ------------------------------------------------------------------ stage 2 (GPU, main process)
def gpu_candidates(seqs: list[tuple], fp, fused) -> tuple[list, list]:
    """Fingerprint and correlation candidates for every sequence, in batches."""
    fp_c: list = []
    corr_c: list = []
    for c0 in range(0, len(seqs), GPU_BATCH):
        part = seqs[c0:c0 + GPU_BATCH]
        fp_c += fp.query_batch([s[4] for s in part])
        corr_c += _scan_candidates(part, fp, fused)
    return fp_c, corr_c


def _scan_candidates(part: list[tuple], fp, fused) -> list[list[tuple]]:
    """Per sequence: (strength, stream id, offset, extra search bits, run, window) from the correlation
    scan and from its coarser runs. `run` is None or (start, end, precision); the offset and the window
    (start, end; None unless a sliding window found it) count from the run's start. Extra bits pay for the choices made beyond the leading values: which window, which run, and for
    a fingerprint inside a run its position. Leading values cost nothing extra, as before windows existed."""
    from ..match.gpu_fused import MAX_PER_QUERY
    out: list[list[tuple]] = [[] for _ in part]
    preps, owner = [], []              # owner: (sequence, run, base bits, window start or None, its length, windows, kept points)
    run_fp, run_owner = [], []
    for i, s in enumerate(part):
        scan = s[5]
        if scan is None:
            continue
        n = len(s[1])
        pieces = [(None, 0.0, scan.lead, scan.windows)]
        for p, q, prec, keys, lead, windows in scan.runs:
            pieces.append(((p, q, prec), math.log2(n / (q - p)), lead, windows))
            run_fp.append(keys)
            run_owner.append((i, (p, q, prec), math.log2(n)))
        for run, base, lead, windows in pieces:
            if lead is not None:
                preps.append(lead)
                owner.append((i, run, base, None, 0, 0, 0))
            if windows is not None:
                starts, lengths, Y, W, thr = windows
                for k in range(len(starts)):
                    m = int(lengths[k])
                    preps.append((Y[k, :m], W[k, :m], m, float(thr[k])))
                    owner.append((i, run, base, int(starts[k]), m, len(starts), int(W[k, :m].sum())))
    if run_fp:
        for (i, run, extra), cands in zip(run_owner, fp.query_batch(run_fp)):
            out[i].extend((c[0], c[1], c[2], extra, run, None) for c in cands[:MAX_PER_QUERY])
    leading: dict[tuple, set] = {}
    windowed: dict[tuple, dict] = {}
    # GPU_BATCH queries a call: they share one candidate buffer, and one full of windows would overflow it
    found = [g for c0 in range(0, len(preps), GPU_BATCH) for g in fused.scan(preps[c0:c0 + GPU_BATCH])]
    for (i, run, base, start, m, k, kept), got in zip(owner, found):
        if start is None:
            out[i].extend((r, sid, off, base, run, None) for r, sid, off in got)
            leading.setdefault((i, run), set()).update((sid, off) for _, sid, off in got)
            continue
        best = windowed.setdefault((i, run), {})
        for r, sid, off in got:        # windows differ in length, so rank by how rare the correlation is
            rare = (kept - 2) / 2 * -math.log2(max(1.0 - r * r, 1e-7))
            key = (sid, off - start)
            if rare > best.get(key, (0.0,))[0]:
                best[key] = (rare, base + math.log2(k), (start, start + m))
    for (i, run), best in windowed.items():
        seen = leading.get((i, run), ())
        top = sorted(((rare, sid, off, extra, run, win) for (sid, off), (rare, extra, win) in best.items()
                      if (sid, off) not in seen), key=lambda t: -t[0])
        out[i].extend(top[:MAX_PER_QUERY])
    return out


# ------------------------------------------------------------------ stage 3 (CPU worker)
OTHER_COLUMNS_MAX = 300   # per matched article: columns given the full scan of the matched seed's streams
OTHER_COLUMNS_SECONDS = 300   # per unit: time for those full scans; columns left over are counted
# A long column whose blocks fit but fail the evidence test is regrown from every start (`verify_candidate`):
# single files took hours and held a worker each. A real match grows in one pass, well inside the limit.
CANDIDATE_SECONDS = 60        # per candidate stream; blocks found before the limit are kept
CANDIDATES_SECONDS = 1800     # per unit: candidates left over are counted


def verify_shard(task: tuple) -> dict:
    shard, seqs, fp_c, corr_c = task
    from ..match.evidence import search_bits
    from ..match.ordered import MAX_CANDIDATES, _dedupe, charge, scan_streams, shift_block, verify_candidate
    from ..report.schema import hit_from_block
    from ..sources.model import Provenance, Sequence
    index = _W["index"]
    t0 = time.time()
    NS, L = index.n_streams, index.raw_length
    corr_search = search_bits(NS, L, 1)
    hits: list[dict] = []
    by_article: dict[int, list[tuple[int, Sequence]]] = {}
    seeds_by_article: dict[int, set] = {}
    matched: set[int] = set()
    n_err = 0
    first_err = None
    n_cut = n_left = 0                 # candidates stopped at their limit; candidates never reached
    unit_deadline = t0 + CANDIDATES_SECONDS

    def verify(values, prec, sid, off, search):
        nonlocal n_cut, n_left
        now = time.time()
        if now > unit_deadline:
            n_left += 1
            return []
        deadline = min(now + CANDIDATE_SECONDS, unit_deadline)
        found = verify_candidate(values, prec, index.stream(sid), off, sid, search, deadline=deadline)
        n_cut += time.time() > deadline
        return found

    for i, (art, values, prec, prov, _, _) in enumerate(seqs):
        p = dict(prov)
        p["bbox"] = tuple(p["bbox"]) if p.get("bbox") else None     # PDF figures: the family's extent on the page
        role = (p.get("extra") or {}).get("role_hint") or "data"     # e.g. 'jitter' from pdf_vector (tier 3)
        s = Sequence(np.asarray(values), True, Provenance(**p), prec, role)
        by_article.setdefault(art, []).append((i, s))
        try:
            search = search_bits(NS, L, len(values))
            blocks = []
            for _, sid, off in fp_c[i][:MAX_CANDIDATES]:
                blocks.extend(verify(s.values, prec, sid, off, search))
            for _, sid, off, extra, run, window in corr_c[i]:
                p, q, run_prec = run or (0, len(s.values), prec)
                part = s.values[p:q]
                found = verify(part, run_prec, sid, off, corr_search + extra)
                if not found and window is not None:
                    # The tolerance has a term in the values' range, and assay standards or an outlier far
                    # from the window can make it too wide for a short block to pass. Look again at the
                    # window with one length either side, for one more bit.
                    a, b = window
                    lo, hi = max(0, 2 * a - b), min(len(part), 2 * b - a)
                    if hi - lo < len(part) and np.ptp(part[lo:hi]) < np.ptp(part):
                        found = [shift_block(x, lo, None) for x in
                                 verify(part[lo:hi], run_prec, sid, off + lo, corr_search + extra + 1)]
                blocks.extend(found if run is None else [shift_block(x, p, run_prec) for x in found])
            for b in charge(s, _dedupe(blocks)):
                hits.append(_hit_record(hit_from_block(s, b, index), s, shard))
                seeds_by_article.setdefault(art, set()).add(index.seed(b.stream_id))
                matched.add(i)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            if first_err is None:                      # kept in the unit's stats, so a failure is not just a count
                first_err = f"{type(e).__name__}: {e} ({p.get('file')}, {p.get('family')})"[:400]
    # Other columns of a matched article: that seed's streams in full. Every column already had the
    # fingerprint lookup and the coarse scan, so this is an add-on, and it is CPU work per column x stream:
    # an article with tens of thousands of spreadsheet columns took hours and >15 GB in one worker. So
    # only columns from a file that holds a match are scanned, at most OTHER_COLUMNS_MAX per article;
    # the rest are counted, not dropped silently.
    n_other_skipped = n_other_timed_out = 0
    deadline = time.time() + OTHER_COLUMNS_SECONDS
    for art, seeds in seeds_by_article.items():
        ids = index.stream_ids_for_seeds(seeds)
        files = {s.provenance.file for i, s in by_article[art] if i in matched}
        rest = [(i, s) for i, s in by_article[art] if i not in matched]
        same = [(i, s) for i, s in rest if s.provenance.file in files]
        n_other_skipped += len(rest) - min(len(same), OTHER_COLUMNS_MAX)
        for i, s in same[:OTHER_COLUMNS_MAX]:
            if time.time() > deadline:
                n_other_timed_out += 1
                continue
            for b in charge(s, scan_streams(s, index, ids, deadline=deadline)):
                hits.append(_hit_record(hit_from_block(s, b, index), s, shard))
                matched.add(i)
            if time.time() > deadline:          # this column's scan was cut short
                n_other_timed_out += 1
    from ..match.jitter import settle_jitter_blocks
    from ..sources.column_pairs import drop_explained
    hits = drop_explained(hits)
    settle_jitter_blocks(hits)          # a block judged plot jitter whose other axis matched too is data
    return {"shard": shard, "hits": hits, "verify_seconds": round(time.time() - t0, 2), "verify_errors": n_err,
            "fp_candidates": int(sum(len(c) for c in fp_c)), "corr_candidates": int(sum(len(c) for c in corr_c)),
            "other_columns_skipped": n_other_skipped, "other_columns_timed_out": n_other_timed_out,
            "verify_error_first": first_err, "candidates_cut": n_cut, "candidates_left": n_left}


def list_shards(corpus: Path, only: list[str] | None = None) -> list[Path]:
    shards = sorted(corpus.glob("*.xml.gz"))
    if only:
        want = {o.replace(".xml.gz", "") for o in only}
        shards = [s for s in shards if _shard_name(s) in want]
    return sorted(shards, key=lambda p: -p.stat().st_size)          # largest first: shorter tail


def run(out_dir: Path, corpus: Path = DEFAULT_CORPUS, shards: list[str] | None = None,
        jobs: int | None = None, index_dir: Path | None = None, margin: float = CORPUS_MARGIN,
        gpu: bool = True, nice: int = 10, max_articles: int = 0, log=print) -> dict:
    paths = list_shards(Path(corpus), shards)
    units = [(_shard_name(p), (str(p), str(out_dir), max_articles)) for p in paths]
    return run_units(Path(out_dir), units, parse_shard, "tables", {"corpus": str(corpus), "max_articles": max_articles},
                     jobs=jobs, index_dir=index_dir, margin=margin, gpu=gpu, nice=nice, log=log)


MIN_FREE_GB = 12.0     # below this much available memory, no new units are queued while any are in flight
WAIT_FREE_GB = 8.0     # below this nothing is queued at all: the run waits for memory (earlyoom acts at ~6.4 GB)
MEM_WAIT_S = 15        # seconds between looks while waiting


def mem_available_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


def _markers(tdir: Path) -> tuple[set[str], set[str]]:
    """The units with a .done file and those with a .gpu_faults file in `tdir`, from one listing."""
    done: set[str] = set()
    faulted: set[str] = set()
    with os.scandir(tdir) as it:
        for e in it:
            n = e.name
            if n.endswith(".done"):
                done.add(n[:-5])
            elif n.endswith(".gpu_faults"):
                faulted.add(n[:-11])
    return done, faulted


def run_units(out_dir: Path, units: list[tuple[str, tuple]], parse_fn, subdir: str, run_info: dict,
              jobs: int | None = None, index_dir: Path | None = None, margin: float = CORPUS_MARGIN,
              gpu: bool = True, nice: int = 10, log=print, on_unit_done=None,
              done_from: list[Path] | None = None, max_tasks_per_worker: int | None = None) -> dict:
    """The three-stage pipeline over named work units. `parse_fn(task)` runs in a CPU worker and returns
    {'shard', 'stats', 'seqs'} like `parse_shard`; results go to <out>/<subdir>/<unit>.jsonl|.stats.json|.done.
    `on_unit_done(shard, stats, hits)` runs in the main process after a unit's hits are written and
    before its .done file (corpus/pmc_pdfs.py keeps the PDFs of hits and clears its spool there).
    `done_from`: earlier run dirs whose <subdir>/<unit>.done files also count as done, so a run can go on
    in a new folder (archive screen, 2026-12-18: ext4 without large_dir refuses new names in a folder
    of ~7.4 million entries, "index full, reach max htree level")
    `max_tasks_per_worker`: replace each CPU worker after this many units (loose supplementary screen,
    2026-12-20: PDF and Word parsing grew ten workers to 15 GB over 5 hours, and the memory guard then
    held the run to one unit at a time). None keeps workers for the whole run."""
    from ..index.lookup import StreamIndex
    from ..match import evidence
    from ..provenance import now_iso, stamp
    out_dir = Path(out_dir)
    tdir = out_dir / subdir
    tdir.mkdir(parents=True, exist_ok=True)
    jobs = jobs or max(1, (os.cpu_count() or 4) // 2 - 2)
    paths = units                  # every unit; todo_paths are those without a .done file
    # One listing of the output folder, not one lookup per unit: with millions of units a restart
    # spent 1-2 hours on per-file checks before screening resumed (archive screen, 2026-12-16).
    done, faulted = _markers(tdir)
    for d in done_from or ():
        done |= _markers(Path(d) / subdir)[0]
    todo_paths = [u for u in units if u[0] not in done]
    index = StreamIndex(index_dir)
    evidence.set_margin(margin)
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
    faults = {u[0]: int((tdir / f"{u[0]}.gpu_faults").read_text() or 0)
              for u in todo_paths if u[0] in faulted}
    cpu_only = {u for u, n in faults.items() if n >= GPU_FAULT_LIMIT}
    if cpu_only:
        log(f"{len(cpu_only)} unit(s) faulted the GPU {GPU_FAULT_LIMIT}x: screening them without it "
            f"(no coarse scan): {', '.join(sorted(cpu_only)[:10])}")
    gpu_dead: list[str] = []      # the unit whose GPU call faulted; the context is unusable after it
    if gpu:
        from ..index.gpu_lookup import GpuFingerprints
        from ..match.gpu_fused import FusedCorrelation
        fp, fused = GpuFingerprints(index), FusedCorrelation(index)
    else:
        fp = fused = None
    (out_dir / "run.json").write_text(json.dumps({
        "started_at": now_iso(), **run_info, "n_shards": len(paths), "margin_bits": margin,
        "jobs": jobs, "gpu": gpu, "index": str(index.path),
        "n_streams": index.n_streams, "provenance": stamp(str(index.path))}, indent=1))
    log(f"{len(paths)} shards ({len(paths) - len(todo_paths)} done) -> {out_dir}; {jobs} CPU workers, "
        f"margin {margin} bits, {index.n_streams} streams" + (", GPU" if gpu else ", CPU only (no coarse scan)"))
    totals = {"articles": 0, "sequences": 0, "eligible": 0, "hits": 0, "shards": 0, "errors": 0}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(jobs, initializer=_init, initargs=(str(index.path), margin, nice),
                  maxtasksperchild=max_tasks_per_worker) as pool:
        # A worker killed from outside (earlyoom, the OOM killer) is replaced by the pool, but the unit
        # it held never reports back and the loop below would wait for it for ever. The workers are
        # never replaced otherwise, so a changed set of pids means a unit was lost. With
        # max_tasks_per_worker a worker also leaves on purpose, with exit code 0; only a nonzero exit
        # (killed by a signal, or a crash) counts as lost.
        workers = {w.pid: w for w in pool._pool}
        last_check = time.time()
        it = iter(todo_paths)
        parsing: list = []
        verifying: dict = {}          # shard -> (async result, stats, gpu seconds)

        def top_up():
            """Keep up to jobs + 2 units in flight (a bounded look-ahead keeps parsed sequences in memory
            small). Memory guard: with less than MIN_FREE_GB available nothing new is queued while units
            are in flight, so they finish and free theirs. Below WAIT_FREE_GB nothing is queued at all:
            once the run holds no unit it waits here for memory to come back. (Until 2026-11-19 it exited
            instead; other jobs' memory use made the PDF run exit and restart 27 times in a day, each
            costing its in-flight units and a 2-minute pause.) scripts/mem_watchdog.sh is the hard stop."""
            while len(parsing) + len(verifying) < jobs + 2 and not gpu_dead:
                avail = mem_available_gb()
                if avail < MIN_FREE_GB and (parsing or verifying):
                    return
                if avail < WAIT_FREE_GB:
                    log(f"only {avail:.1f} GB of memory available: waiting until {WAIT_FREE_GB:.0f} GB is free")
                    while mem_available_gb() < WAIT_FREE_GB:
                        time.sleep(MEM_WAIT_S)
                    log("memory is back: continuing")
                p = next(it, None)
                if p is None:
                    return
                parsing.append(pool.apply_async(parse_fn, (p[1],)))

        top_up()
        while parsing or verifying:
            progressed = False
            done_p = [r for r in parsing if r.ready()]
            for r in done_p:
                parsing.remove(r)
                progressed = True
                res = r.get()
                shard, st = res["shard"], res["stats"]
                if gpu_dead:
                    continue              # not screened: no .done, the restarted run resumes it
                tg = time.time()
                looked = [o for o in (index, fp) if hasattr(o, "lookups_given_up")]
                n_pre = [(o.prefix_lookups, o.lookups_given_up) for o in looked]
                if "error" in st or not res["seqs"]:
                    fp_c = corr_c = [[] for _ in res["seqs"]]
                elif gpu and shard in cpu_only:
                    fp_c = [[(c.support, c.stream_id, c.offset) for c in index.query(q[1], q[2])]
                            for q in res["seqs"]]
                    corr_c = [[] for _ in res["seqs"]]
                    st["coarse_scan_skipped"] = f"GPU faulted {faults[shard]}x on this unit"
                else:
                    try:
                        if gpu:
                            n_drop, n_cut = getattr(fused, "dropped", 0), getattr(fused, "overflowed", 0)
                            fp_c, corr_c = gpu_candidates(res["seqs"], fp, fused)
                            # coarse sequences that got no correlation scan (too many windows above their
                            # threshold: degenerate values), and scans cut at the candidate buffer
                            if getattr(fused, "dropped", 0) > n_drop:
                                st["coarse_dropped"] = fused.dropped - n_drop
                            if getattr(fused, "overflowed", 0) > n_cut:
                                st["coarse_scans_cut"] = fused.overflowed - n_cut
                        else:
                            fp_c = [[(c.support, c.stream_id, c.offset) for c in index.query(q[1], q[2])]
                                    for q in res["seqs"]]
                            corr_c = [[] for _ in res["seqs"]]
                    except Exception as e:  # noqa: BLE001
                        if gpu and _is_device_fault(e):
                            n = faults.get(shard, 0) + 1
                            (tdir / f"{shard}.gpu_faults").write_text(str(n))
                            gpu_dead.append(shard)
                            log(f"GPU fault on {shard} (#{n} for this unit): {type(e).__name__}: "
                                f"{str(e).splitlines()[0]}; finishing in-flight units, then stopping for a restart")
                            continue
                        st["error"] = f"gpu: {type(e).__name__}: {e}"
                        st["traceback"] = traceback.format_exc()
                        fp_c = corr_c = [[] for _ in res["seqs"]]
                # sequences whose fingerprint lookup covered too many index entries (long columns of
                # 3- or 4-digit values, degenerate spacing): looked up on a prefix, or not at all
                for o, (n_p, n_g) in zip(looked, n_pre):
                    if o.prefix_lookups > n_p:
                        st["lookup_prefix"] = st.get("lookup_prefix", 0) + o.prefix_lookups - n_p
                    if o.lookups_given_up > n_g:
                        st["lookup_given_up"] = st.get("lookup_given_up", 0) + o.lookups_given_up - n_g
                gs = round(time.time() - tg, 2)
                verifying[shard] = (pool.apply_async(verify_shard, ((shard, res["seqs"], fp_c, corr_c),)), st, gs)
            for shard in [s for s, v in verifying.items() if v[0].ready()]:
                progressed = True
                r, st, gs = verifying.pop(shard)
                v = r.get()
                hits = v["hits"]
                st.update({k: v[k] for k in ("verify_seconds", "verify_errors", "fp_candidates", "corr_candidates",
                                             "other_columns_skipped", "other_columns_timed_out",
                                             "candidates_cut", "candidates_left")})
                if v.get("verify_error_first"):
                    st["verify_error_first"] = v["verify_error_first"]
                    log(f"  {shard}: {v['verify_errors']} sequence(s) failed in verification, first: {v['verify_error_first']}")
                st["gpu_seconds"] = gs
                st["hits"] = len(hits)
                with open(tdir / f"{shard}.jsonl.tmp", "w") as f:
                    for h in hits:
                        f.write(json.dumps(h) + "\n")
                os.replace(tdir / f"{shard}.jsonl.tmp", tdir / f"{shard}.jsonl")
                (tdir / f"{shard}.stats.json").write_text(json.dumps(st, indent=1))
                if on_unit_done is not None:
                    on_unit_done(shard, st, hits)
                if "error" not in st:
                    (tdir / f"{shard}.done").write_text(now_iso())
                totals["shards"] += 1
                totals["errors"] += "error" in st
                for k in ("articles", "sequences", "eligible"):
                    totals[k] += st.get(k, 0)
                totals["hits"] += len(hits)
                el = time.time() - t0
                log(f"[{el:8.1f}s] {totals['shards']}/{len(todo_paths)} {shard}: {st.get('articles', 0)} articles, "
                    f"{st.get('eligible', 0)}/{st.get('sequences', 0)} eligible ({st.get('coarse', 0)} coarse), "
                    f"parse {st.get('parse_seconds')}s, gpu {gs}s, verify {st.get('verify_seconds')}s, {len(hits)} hits"
                    + (f"  ERROR {st['error']}" if "error" in st else "")
                    + f" | total {totals['articles']} articles, {totals['hits']} hits, "
                    f"{totals['articles'] / max(el, 1e-9):.0f} articles/s")
            top_up()
            if not progressed:
                time.sleep(0.05)
                if time.time() - last_check > 2:
                    last_check = time.time()
                    live = {w.pid: w for w in pool._pool}
                    gone = [w for pid, w in workers.items() if pid not in live]
                    if any(w.exitcode not in (0, None) for w in gone):
                        raise WorkerLost(f"a worker process was killed (out of memory?) after {totals['shards']} units; "
                                         "its unit has no .done file, so a rerun resumes it")
                    # recycled workers are dropped; one not yet reaped is kept and checked again
                    workers = {**{w.pid: w for w in gone if w.exitcode is None}, **live}
    totals["seconds"] = round(time.time() - t0, 1)
    if gpu_dead:
        raise GpuFault(f"CUDA context lost on unit {gpu_dead[0]} after {totals['shards']} units; rerun to resume")
    return totals

