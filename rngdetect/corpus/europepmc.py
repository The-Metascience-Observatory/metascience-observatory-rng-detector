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
   fingerprint key ranges and, for coarse sequences, its correlation-scan prefix.
2. Main process, which owns the GPU: stage A fingerprint lookup for every sequence
   (index/gpu_lookup.py, identical candidates to StreamIndex.query, ~0.05 ms per sequence) and the
   coarse correlation scan for coarse sequences (match/gpu_fused.py, every window of every
   indexed stream, ~0.7 ms per sequence). Coarse means fewer than half the 4-windows can be
   fingerprinted, the same rule as `match_ordered`.
3. CPU worker (`verify_shard`): exact float64 verification and block growth of the candidates
   (`verify_candidate`), then a full scan of a matched seed's streams for the other columns of the
   same article.

This reproduces `match_ordered` + the known-seed pass of `screen_sequences`, with the correlation
scan widened from the shortlist seeds to every indexed stream. Trend-plus-noise matching is not run
on tables: it costs ~25x more per sequence and table columns rarely carry a fitted trend.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

DEFAULT_CORPUS = Path("/media/dan/data/metascience_datasets/datasets/europepmc_oa_fulltext-xml_2026-07-25")
CORPUS_MARGIN = 36.0          # ~10 + log2(4e7 sequences): <~1/1000 expected chance hits corpus-wide
GPU_BATCH = 4096              # sequences per GPU call

_W: dict = {}                 # per-worker state


def _iter_articles(path: Path):
    here = Path(__file__).resolve().parents[3]
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from europePMC_screening_system.screen import iter_articles
    return iter_articles(path)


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
    import xml.etree.ElementTree as ET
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


def max_excess_bits(values: np.ndarray, precision: float, n_streams: int, L: int) -> float:
    """Upper bound on a match's excess evidence: a perfect fit of every point, the smallest search."""
    from ..match.affine import tolerance
    from ..match.evidence import ordered_bits, search_bits
    tol = tolerance(precision, float(np.ptp(values)) or 1.0)
    return ordered_bits(values, tol, len(values)) - search_bits(n_streams, L, 1)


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
    for k in ("file", "sheet", "cells"):          # supplementary spreadsheets (corpus/pmc_sheets.py)
        if ex.get(k) is not None:
            d["context"][k] = ex[k]
    return d


def _shard_name(path) -> str:
    return Path(path).name.replace(".xml.gz", "")


# ------------------------------------------------------------------ stage 1 (CPU worker)
def parse_shard(task: tuple) -> dict:
    """Sequences of one shard worth matching, with their GPU query preparations."""
    path, out_dir, max_articles = task
    from ..index.gpu_lookup import prepare as fp_prepare
    from ..index.lookup import StreamIndex
    from ..match import evidence
    from ..match.gpu_fused import FusedCorrelation
    from ..match.ordered import COARSE_FRACTION, clip_mask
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
                if max_excess_bits(s.values, s.precision, index.n_streams, index.raw_length) < evidence.MARGIN_BITS:
                    continue
                st["eligible"] += 1
                st["eligible_len_hist"][b] = st["eligible_len_hist"].get(b, 0) + 1
                coarse = StreamIndex.usable_fraction(s.values, s.precision) < COARSE_FRACTION
                st["coarse"] += coarse
                seqs.append((k, s.values, s.precision, s.provenance.to_dict(), fp_prepare(s.values, s.precision),
                             FusedCorrelation.prepare(s.values, s.precision, clip_mask) if coarse else None))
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
        idx = [i for i, s in enumerate(part) if s[5] is not None]
        got = fused.scan([part[i][5] for i in idx]) if idx else []
        cc = [[] for _ in part]
        for i, g in zip(idx, got):
            cc[i] = g
        corr_c += cc
    return fp_c, corr_c


# ------------------------------------------------------------------ stage 3 (CPU worker)
def verify_shard(task: tuple) -> dict:
    shard, seqs, fp_c, corr_c = task
    from ..match.evidence import search_bits
    from ..match.ordered import MAX_CANDIDATES, _dedupe, scan_streams, verify_candidate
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
    for i, (art, values, prec, prov, _, _) in enumerate(seqs):
        p = dict(prov)
        p["bbox"] = None
        s = Sequence(np.asarray(values), True, Provenance(**p), prec, "data")
        by_article.setdefault(art, []).append((i, s))
        try:
            search = search_bits(NS, L, len(values))
            blocks = []
            for _, sid, off in fp_c[i][:MAX_CANDIDATES]:
                blocks.extend(verify_candidate(s.values, prec, index.stream(sid), off, sid, search))
            for _, sid, off in corr_c[i]:
                blocks.extend(verify_candidate(s.values, prec, index.stream(sid), off, sid, corr_search))
            for b in _dedupe(blocks):
                hits.append(_hit_record(hit_from_block(s, b, index), s, shard))
                seeds_by_article.setdefault(art, set()).add(index.seed(b.stream_id))
                matched.add(i)
        except Exception:  # noqa: BLE001
            n_err += 1
    for art, seeds in seeds_by_article.items():       # other columns of a matched article: that seed in full
        ids = index.stream_ids_for_seeds(seeds)
        for i, s in by_article[art]:
            if i in matched:
                continue
            for b in scan_streams(s, index, ids):
                hits.append(_hit_record(hit_from_block(s, b, index), s, shard))
                matched.add(i)
    return {"shard": shard, "hits": hits, "verify_seconds": round(time.time() - t0, 2), "verify_errors": n_err,
            "fp_candidates": int(sum(len(c) for c in fp_c)), "corr_candidates": int(sum(len(c) for c in corr_c))}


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


def run_units(out_dir: Path, units: list[tuple[str, tuple]], parse_fn, subdir: str, run_info: dict,
              jobs: int | None = None, index_dir: Path | None = None, margin: float = CORPUS_MARGIN,
              gpu: bool = True, nice: int = 10, log=print) -> dict:
    """The three-stage pipeline over named work units. `parse_fn(task)` runs in a CPU worker and returns
    {'shard', 'stats', 'seqs'} like `parse_shard`; results go to <out>/<subdir>/<unit>.jsonl|.stats.json|.done."""
    from ..index.lookup import StreamIndex
    from ..match import evidence
    from ..provenance import now_iso, stamp
    out_dir = Path(out_dir)
    tdir = out_dir / subdir
    tdir.mkdir(parents=True, exist_ok=True)
    jobs = jobs or max(1, (os.cpu_count() or 4) // 2 - 2)
    paths = units
    todo_paths = [u for u in units if not (tdir / (u[0] + ".done")).exists()]
    index = StreamIndex(index_dir)
    evidence.set_margin(margin)
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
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
    with ctx.Pool(jobs, initializer=_init, initargs=(str(index.path), margin, nice)) as pool:
        it = iter(todo_paths)
        parsing: list = []
        verifying: dict = {}          # shard -> (async result, stats, gpu seconds)

        def submit_parse():
            p = next(it, None)
            if p is not None:
                parsing.append(pool.apply_async(parse_fn, (p[1],)))

        for _ in range(jobs + 2):          # bounded look-ahead keeps parsed sequences in memory small
            submit_parse()
        while parsing or verifying:
            progressed = False
            done_p = [r for r in parsing if r.ready()]
            for r in done_p:
                parsing.remove(r)
                progressed = True
                res = r.get()
                shard, st = res["shard"], res["stats"]
                tg = time.time()
                if "error" in st or not res["seqs"]:
                    fp_c = corr_c = [[] for _ in res["seqs"]]
                else:
                    try:
                        if gpu:
                            fp_c, corr_c = gpu_candidates(res["seqs"], fp, fused)
                        else:
                            fp_c = [[(c.support, c.stream_id, c.offset) for c in index.query(q[1], q[2])]
                                    for q in res["seqs"]]
                            corr_c = [[] for _ in res["seqs"]]
                    except Exception as e:  # noqa: BLE001
                        st["error"] = f"gpu: {type(e).__name__}: {e}"
                        st["traceback"] = traceback.format_exc()
                        fp_c = corr_c = [[] for _ in res["seqs"]]
                gs = round(time.time() - tg, 2)
                verifying[shard] = (pool.apply_async(verify_shard, ((shard, res["seqs"], fp_c, corr_c),)), st, gs)
                if len(parsing) + len(verifying) < jobs + 2:
                    submit_parse()
            for shard in [s for s, v in verifying.items() if v[0].ready()]:
                progressed = True
                r, st, gs = verifying.pop(shard)
                v = r.get()
                hits = v["hits"]
                st.update({k: v[k] for k in ("verify_seconds", "verify_errors", "fp_candidates", "corr_candidates")})
                st["gpu_seconds"] = gs
                st["hits"] = len(hits)
                with open(tdir / f"{shard}.jsonl.tmp", "w") as f:
                    for h in hits:
                        f.write(json.dumps(h) + "\n")
                os.replace(tdir / f"{shard}.jsonl.tmp", tdir / f"{shard}.jsonl")
                (tdir / f"{shard}.stats.json").write_text(json.dumps(st, indent=1))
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
                if len(parsing) + len(verifying) < jobs + 2:
                    submit_parse()
            if not progressed:
                time.sleep(0.05)
    totals["seconds"] = round(time.time() - t0, 1)
    return totals

