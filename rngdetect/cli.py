"""rngdetect: find values that are the output of a seeded random-number generator.

See README.md for the commands and the one-off index build, and docs/ for the generator exports,
corpus screens and exports."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# One math thread per process: parallelism comes from worker processes, and multithreaded
# BLAS inside each worker oversubscribes the machine. Must be set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from . import config


def cmd_build_index(a):
    from .index.build import build_index
    from .generators.seeds import default_seeds
    seeds = default_seeds(a.max_seed)
    specs = None
    if a.date_seeds:
        from .generators import SPEC_BY_NAME
        from .generators.seeds import date_seeds
        y0, y1 = (int(y) for y in a.date_years.split("-")) if a.date_years else config.DATE_SEED_YEARS
        seeds = date_seeds(y0, y1)
        specs = [SPEC_BY_NAME[n] for n in config.DATE_SEED_STREAMS]
        if a.out is None:
            a.out = config.date_index_dir()
        if a.length is None:
            a.length = config.DATE_SEED_LENGTH
    if a.length is None:
        a.length = config.RAW_LENGTH
    if a.decoy:
        from .generators.seeds import decoy_seeds
        seeds = decoy_seeds(len(seeds))
        if a.out is None:
            a.out = config.index_dir().parent / "index_decoy"
    if a.generators:
        from .generators import STREAM_SPECS
        want = [g.strip() for g in a.generators.split(",") if g.strip()]
        specs = [sp for sp in STREAM_SPECS if any(sp.generator.startswith(g) for g in want)]
        if not specs:
            raise SystemExit(f"no stream types match --generators {a.generators}")
    build_index(a.out, seeds=seeds, raw_length=a.length, fp_length=a.length, jobs=a.jobs, specs=specs)


def cmd_matlab_seeds(a):
    from .generators.seeds import default_seeds
    print("\n".join(str(s) for s in default_seeds(a.max_seed)))


def cmd_matlab_check(a):
    from .generators.matlab import check_export
    print("\n".join(check_export(a.dir)))


def cmd_stata_seeds(a):
    from .generators.stata import export_seeds
    print("\n".join(str(s) for s in export_seeds()))


def cmd_stata_check(a):
    from .generators.stata import check_export
    print("\n".join(check_export(a.dir)))


def cmd_extract(a):
    from .sources import registry
    registry.set_raster(a.raster)
    seqs = registry.extract(a.path)
    print(f"{len(seqs)} sequences")
    for s in seqs:
        p = s.provenance
        print(f"{p.source_kind:10s} {p.locator:18s} {p.family:14s} {p.axis:6s} {p.scope:10s} "
              f"role={s.role_hint:8s} n={len(s):5d} ordered={s.ordered} precision={s.precision:g}"
              + (" calibrated" if s.calibration else ""))


def _margin_arg(v: str) -> float | str:
    if v.strip().lower() == "auto":
        return "auto"
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of bits or 'auto', got {v!r}") from None


def _warn(msg: str) -> None:
    """A warning on stderr, yellow when stderr is a terminal."""
    if sys.stderr.isatty():
        msg = f"\033[33m{msg}\033[0m"
    print(msg, file=sys.stderr, flush=True)


def _cuda_or_fallback(what: str) -> bool:
    """True if PyTorch with CUDA is usable; otherwise warn that `what` falls back to the CPU."""
    from .match.gpu import available
    if available():
        return True
    _warn(f"warning: no CUDA device (or PyTorch with CUDA) found; {what}")
    return False


def cmd_screen(a):
    from .screen import screen_file, screen_paths
    from .sources.registry import require_spreadsheet_readers
    require_spreadsheet_readers()
    if a.gpu and not _cuda_or_fallback("--gpu ignored, screening on the CPU (slower; same hits)"):
        a.gpu = False
    if a.matchers == "auto":       # the paired scan takes ~1-2 min per raster family on the CPU, seconds on the GPU
        a.matchers = "ordered,sorted,trend,paired,column-pairs" if a.gpu else "ordered,sorted,trend,column-pairs"
        if not a.gpu and a.raster:
            print("note: paired (x, y) matching for raster scatters runs with --gpu "
                  "(or add it on the CPU with --matchers ordered,sorted,trend,paired)", file=sys.stderr)
    date_index = _date_index() if getattr(a, "date_seeds", False) else None
    if a.out is None:
        from .match import evidence
        if a.margin_bits not in (None, "auto"):
            evidence.set_margin(a.margin_bits)
        out = lambda res: print(json.dumps(res, indent=1 if a.verbose else None)[:20000] if a.verbose else _brief(res))

        def date_pass(paths):
            """--date-seeds: the same files against the date-seed index, DATE_EXTRA_BITS more margin."""
            if date_index is None:
                return
            base = evidence.MARGIN_BITS
            evidence.set_margin(base + config.DATE_EXTRA_BITS)
            try:
                for p in paths:
                    res = screen_file(p, date_index, a.deep, a.gpu, tuple(a.matchers.split(",")), a.raster)
                    res["pass"] = "date_seeds"
                    print("date seeds: " + _brief(res) if not a.verbose else json.dumps(res, indent=1)[:20000])
            finally:
                evidence.set_margin(base)

        if a.margin_bits != "auto":
            for p in a.inputs:
                out(screen_file(p, a.index, a.deep, a.gpu, tuple(a.matchers.split(",")), a.raster))
            date_pass(a.inputs)
            return
        from .screen import apply_set_margin, auto_margin_bits, collect_paths
        results = [screen_file(p, a.index, a.deep, a.gpu, tuple(a.matchers.split(",")), a.raster)
                   for p in collect_paths(a.inputs, raster=a.raster)]
        n = sum(r.get("n_sequences") or 0 for r in results)
        bits = auto_margin_bits(n)
        kept, aside = apply_set_margin(results, bits)
        for r in results:
            out(r)
        print(f"auto margin: {n:,} sequences -> {bits:.1f} bits; kept {kept} hits, set aside {aside}", file=sys.stderr)
        if date_index is not None:        # at the set's margin plus the extra bit
            evidence.set_margin(bits)
            date_pass(collect_paths(a.inputs, raster=a.raster))
    else:
        screen_paths(a.inputs, a.out, jobs=a.jobs, index_dir=a.index, deep=a.deep, nice=a.nice, gpu=a.gpu,
                     matchers=tuple(a.matchers.split(",")), margin=a.margin_bits, raster=a.raster)
        if date_index is not None:
            from .match import evidence
            m = a.margin_bits if a.margin_bits == "auto" else \
                (a.margin_bits if a.margin_bits is not None else evidence.MARGIN_BITS) + config.DATE_EXTRA_BITS
            print(f"date-seed pass: index {date_index} -> {Path(a.out) / 'date_seeds'}", flush=True)
            screen_paths(a.inputs, Path(a.out) / "date_seeds", jobs=a.jobs, index_dir=date_index, deep=a.deep,
                         nice=a.nice, gpu=a.gpu, matchers=tuple(a.matchers.split(",")), margin=m, raster=a.raster)


def _brief(res) -> str:
    lines = [f"{res['file']}: {res['n_sequences']} sequences, {len(res['hits'])} hits, {res['seconds']}s"
             + (f"  ERROR {res['error']}" if res.get("error") else "")]
    for h in res["hits"]:
        lines.append(f"  tier {h['tier']} {h['kind']:7s} {h['locator']:14s} {h['family']:12s} axis={h['axis']} "
                     f"[{h['scope']}] role={h['role_hint']} {h['generator']} seed={h['seed']} offset={h['offset']} "
                     f"n={h['n']} rel_resid={h['rel_resid']:.1e} excess_bits={h['excess_bits']:.0f}")
    return "\n".join(lines)


def cmd_summary(a):
    from .report.summary import summarize
    df = summarize(a.run_dir, a.min_tier)
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"wrote {a.csv} ({len(df)} rows)")
    with_hits = df[df["n_hits"] > 0] if len(df) else df
    print(f"{len(df)} files, {len(with_hits)} with hits (tier <= {a.min_tier})")
    if len(with_hits):
        print(with_hits.head(a.top).to_string(index=False))


def cmd_coverage(a):
    from .report.coverage import coverage_summary, coverage_table
    df = coverage_table(a.run_dir)
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"wrote {a.csv} ({len(df)} rows)")
    print(coverage_summary(df))


def cmd_replay_kits(a):
    from .report.workbench import fill_replay_kits
    only = [l.strip() for l in Path(a.only).read_text().split() if l.strip()] if a.only else None
    rep = fill_replay_kits(Path(a.project), Path(a.europepmc), sheet_runs=[Path(r) for r in a.pmc_sheets or []],
                           only=only, check=not a.no_check)
    print(json.dumps(rep, indent=1))


def cmd_export_workbench(a):
    if a.europepmc:
        from .report.workbench import export_europepmc
        rep = export_europepmc(Path(a.run_dir), Path(a.project),
                               pmcids=Path(a.pmcids) if a.pmcids else None,
                               verdicts=Path(a.verdicts) if a.verdicts else None,
                               corpus=Path(a.corpus) if a.corpus else None, jobs=a.jobs,
                               push=a.push, dry_run=a.dry_run,
                               sheet_runs=[Path(r) for r in a.pmc_sheets or []],
                               triage=Path(a.triage) if a.triage else None,
                               pdf_runs=[Path(r) for r in a.pmc_pdfs or []],
                               file_runs=[Path(r) for r in a.file_runs or []],
                               table_hits=not a.no_table_hits)
        short = {k: v for k, v in rep.items() if k != "papers"}
        short["papers"] = rep["papers"][:20]
        print(json.dumps(short, indent=1))
        return
    from .report.workbench import export
    rep = export(Path(a.run_dir), Path(a.project), push=a.push, dry_run=a.dry_run,
                 only_known_papers=a.only_known_papers, only_with_findings=a.only_with_findings)
    short = {k: v for k, v in rep.items() if k not in ("unmapped_files", "papers_with_findings")}
    short["papers_with_findings"] = rep["papers_with_findings"][:20]
    print(json.dumps(short, indent=1))


def _date_index() -> Path:
    """The date-seed index for a --date-seeds pass; stops with the build command when it is missing."""
    d = config.date_index_dir()
    if not (d / "meta.json").exists():
        raise SystemExit(f"--date-seeds: no date-seed index at {d}; build it once with `rngdetect build-index --date-seeds`")
    return d


def _date_pass(a, default_margin: float, run):
    """Second pass of a corpus command for --date-seeds: the same units against the date-seed index,
    at DATE_EXTRA_BITS more margin, written to <out>/date_seeds so the main results stay as they are.
    `run(out, index_dir, margin)` is the command's own run with those three replaced."""
    if not getattr(a, "date_seeds", False):
        return None
    index = _date_index()
    margin = (a.margin_bits if a.margin_bits is not None else default_margin) + config.DATE_EXTRA_BITS
    print(f"date-seed pass: index {index}, margin {margin} bits -> {Path(a.out) / 'date_seeds'}", flush=True)
    return _corpus_run(a, lambda: run(Path(a.out) / "date_seeds", index, margin))


def _print_date_pass(tot) -> None:
    if tot is not None:
        print(json.dumps({"date_seeds": tot}))


def _corpus_run(a, run):
    """Run a corpus screen (`run()` returns its totals; it reads a.cpu when called). Without CUDA it falls
    back to --cpu with a warning. A GPU fault leaves the CUDA context unusable, so the command exits with
    GPU_FAULT_EXIT; a rerun resumes on a fresh one."""
    from .corpus.europepmc import GPU_FAULT_EXIT, GpuFault
    from .sources.registry import require_spreadsheet_readers, set_column_pairs
    require_spreadsheet_readers()
    set_column_pairs(getattr(a, "column_pairs", False))      # read by the workers that open the files
    if not a.cpu and not _cuda_or_fallback(
            "running on the CPU as with --cpu: fingerprint matching only, no coarse scan, so fewer hits"):
        a.cpu = True
    try:
        return run()
    except GpuFault as e:
        print(f"GPU fault: {e}", flush=True)
        sys.exit(GPU_FAULT_EXIT)


def cmd_europepmc(a):
    from .corpus.europepmc import CORPUS_MARGIN, DEFAULT_CORPUS, run
    shards = a.shards.split(",") if a.shards else None
    if a.shard_list:
        shards = [l.strip() for l in Path(a.shard_list).read_text().split() if l.strip()]
    go = lambda out, index, margin: run(out, Path(a.corpus or DEFAULT_CORPUS), shards, jobs=a.jobs, index_dir=index,
                                        margin=margin, gpu=not a.cpu, nice=a.nice, max_articles=a.max_articles)
    tot = _corpus_run(a, lambda: go(Path(a.out), a.index, a.margin_bits if a.margin_bits is not None else CORPUS_MARGIN))
    print(json.dumps(tot))
    _print_date_pass(_date_pass(a, CORPUS_MARGIN, go))


def cmd_pmc_sheets(a):
    from .corpus.europepmc import CORPUS_MARGIN
    from .corpus.pmc_sheets import DEFAULT_MIRROR, FILE_TIMEOUT, MAX_ROWS, run
    pmcids = None
    if a.pmcids:
        pmcids = {l.strip().split()[0] for l in Path(a.pmcids).read_text().splitlines() if l.strip()}
    go = lambda out, index, margin: run(out, Path(a.mirror or DEFAULT_MIRROR), pmcids, jobs=a.jobs, index_dir=index,
              margin=margin, gpu=not a.cpu,
              nice=a.nice, max_rows=a.max_rows or MAX_ROWS, timeout=a.file_timeout or FILE_TIMEOUT,
              exts={e if e.startswith(".") else "." + e for e in a.ext.lower().split(",")} if a.ext else None)
    tot = _corpus_run(a, lambda: go(Path(a.out), a.index, a.margin_bits if a.margin_bits is not None else CORPUS_MARGIN))
    print(json.dumps(tot))
    _print_date_pass(_date_pass(a, CORPUS_MARGIN, go))


def cmd_pmc_pdfs(a):
    from .corpus import pmc_pdfs
    ids = set(Path(a.pmcids).read_text().split()) if a.pmcids else None
    tot = _corpus_run(a, lambda: pmc_pdfs.run(Path(a.out), fraction=a.fraction, pmcids=ids, jobs=a.jobs, index_dir=a.index,
                       margin=a.margin_bits, gpu=not a.cpu, nice=a.nice, mirror=Path(a.mirror),
                       unit_articles=a.unit_articles, metadata=a.metadata, fetch_threads=a.fetch_threads,
                       save_values=not a.no_save_values))
    print(json.dumps(tot))


def cmd_fileset(a):
    from .corpus.fileset import SET_MARGIN, run
    from .corpus.pmc_sheets import FILE_TIMEOUT
    go = lambda out, index, margin, done_from: run(out, [Path(r) for r in a.roots], jobs=a.jobs, index_dir=index,
              margin=margin, gpu=not a.cpu,
              nice=a.nice, timeout=a.file_timeout or FILE_TIMEOUT,
              exts={e if e.startswith(".") else "." + e for e in a.ext.lower().split(",")} if a.ext else None,
              min_bytes=a.min_bytes, max_bytes=a.max_bytes, cache_list=a.cache_list, done_from=done_from)
    tot = _corpus_run(a, lambda: go(Path(a.out), a.index, a.margin_bits if a.margin_bits is not None else SET_MARGIN,
                                    [Path(d) for d in a.done_from or []]))
    print(json.dumps(tot))
    # the date pass resumes from earlier date passes only: a main run's finished files are not date-screened
    _print_date_pass(_date_pass(a, SET_MARGIN, lambda out, index, margin: go(
        out, index, margin, [Path(d) / "date_seeds" for d in a.done_from or []])))


def cmd_arxiv_src(a):
    from .corpus import arxiv_src
    shards = a.shards.split(",") if a.shards else None
    if a.shard_list:
        shards = [l.strip() for l in Path(a.shard_list).read_text().split() if l.strip()]
    go = lambda out, index, margin: arxiv_src.run(out, Path(a.corpus), shards, jobs=a.jobs, index_dir=index,
                       margin=margin, gpu=not a.cpu, nice=a.nice, max_papers=a.max_papers,
                       timeout=a.file_timeout)
    tot = _corpus_run(a, lambda: go(Path(a.out), a.index, a.margin_bits))
    print(json.dumps(tot))
    _print_date_pass(_date_pass(a, arxiv_src.MARGIN, go))


def cmd_review_tables(a):
    from .corpus.europepmc import DEFAULT_CORPUS
    from .report.table_review import build, write_html
    run = Path(a.run)
    triage = Path(a.triage) if a.triage else None
    context = Path(a.context) if a.context else run / "review_context.json"
    data = build(run, triage, context, Path(a.corpus or DEFAULT_CORPUS), jobs=a.jobs)
    out = Path(a.out or str(run).rstrip("/") + "_reviewer.html")
    write_html(data, out)
    print(json.dumps({k: data[k] for k in ("n_articles", "n_hits", "cells_total", "cells_placed")}), "->", out)


def cmd_verify(a):
    from .report.replay import comparison_table, replay_script
    res = json.loads(Path(a.result).read_text())
    hits = [h for h in res["hits"] if h["tier"] <= a.min_tier]
    if a.hit is not None:
        hits = [res["hits"][a.hit]]
    print(replay_script(hits))
    for h in hits if a.table else []:
        print(f"\n== {h['locator']} {h['family']} axis {h['axis']} [{h['scope']}] {h['generator']} seed {h['seed']} ==")
        print(comparison_table(h, a.limit))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rngdetect", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-index", help="generate streams and fingerprints (one-off, several GB)")
    b.add_argument("--out", type=Path, default=None, help=f"default {config.index_dir()}")
    b.add_argument("--max-seed", type=int, default=1023, help="index every seed 0..N plus the special seeds")
    b.add_argument("--length", type=int, default=None,
                   help=f"draws kept per stream (default {config.RAW_LENGTH}; {config.DATE_SEED_LENGTH} with --date-seeds)")
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--decoy", action="store_true",
                   help="index the same stream types for random seeds nobody types (default out: index_decoy); "
                        "screening against it measures the chance-hit rate")
    b.add_argument("--date-seeds", action="store_true",
                   help="build the optional date-seed index (default out: index_dates): every day of "
                        f"{config.DATE_SEED_YEARS[0]}-{config.DATE_SEED_YEARS[1]} as YYYYMMDD and YYMMDD, for NumPy, R and "
                        "Python uniform streams only. Screening commands search it only when given --date-seeds")
    b.add_argument("--date-years", default=None, metavar="FIRST-LAST", help="years for --date-seeds (e.g. 2015-2027)")
    b.add_argument("--generators", default=None,
                   help="only these generators, comma-separated name prefixes (e.g. vba_ or stata_,r_mt)")
    b.set_defaults(fn=cmd_build_index)

    ms = sub.add_parser("matlab-seeds", help="print the seed list for scripts/matlab_export_randn.m")
    ms.add_argument("--max-seed", type=int, default=1023)
    ms.set_defaults(fn=cmd_matlab_seeds)

    mc = sub.add_parser("matlab-check", help="check a MATLAB export (rand vs Python, randi/randperm, legacy seeds)")
    mc.add_argument("--dir", type=Path, default=None, help="default ~/.cache/rngdetect/matlab_export")
    mc.set_defaults(fn=cmd_matlab_check)

    ss = sub.add_parser("stata-seeds", help="print the seed list for scripts/stata_export.do (main index, then decoy)")
    ss.set_defaults(fn=cmd_stata_seeds)

    sc = sub.add_parser("stata-check", help="check a Stata export (runiform vs the reimplementation, rnormal parts, "
                                            "uniforms used by the other functions)")
    sc.add_argument("--dir", type=Path, default=None, help="default ~/.cache/rngdetect/stata_export")
    sc.set_defaults(fn=cmd_stata_check)

    e = sub.add_parser("extract", help="list the sequences an input yields (no matching)")
    e.add_argument("path")
    e.add_argument("--raster", action="store_true", help="also read raster figures (image files, images in PDFs)")
    e.set_defaults(fn=cmd_extract)

    s = sub.add_parser("screen", help="screen files or folders")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", default=None, help="write one JSON per file here (enables parallel, resumable runs)")
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                   help="worker processes (default: half the CPUs, leaving the rest for other work)")
    s.add_argument("--nice", type=int, default=10, help="scheduling niceness for workers (0 = normal priority)")
    s.add_argument("--index", type=Path, default=None)
    s.add_argument("--deep", action="store_true", help="order-free, coarse, trend and paired matching against every indexed seed, not only the shortlist (slow on CPU; use with --gpu)")
    s.add_argument("--gpu", action="store_true", help="propose order-free, coarse, trend and paired candidates on a CUDA GPU (PyTorch); "
                   "verification stays on the CPU. Each worker holds about 2 GB of GPU memory (every stream, for the trend pass), so use few --jobs")
    s.add_argument("--raster", action="store_true",
                   help="also read raster figures: image files (PNG, JPEG, TIFF, ...) and images embedded in PDFs. "
                        "Off by default: marker detection in images is not yet validated on real papers beyond one known case")
    s.add_argument("--matchers", default="auto",
                   help="comma-separated passes to run: ordered, sorted, trend (trend plus noise), "
                        "paired (x, y scatter points without drawing order, e.g. raster images). "
                        "column-pairs (one spreadsheet column that is another plus, or times, generated noise). "
                        "auto (default): all five with --gpu, all but paired without")
    s.add_argument("--margin-bits", type=_margin_arg, default=None,
                   help="evidence margin in bits (default 10, per sequence), or auto: screen at 10, then keep "
                        "only hits that clear 10 + log2(N), N = sequences in all the files screened")
    s.add_argument("-v", "--verbose", action="store_true")
    s.add_argument("--date-seeds", action="store_true", help="after the main pass, screen the same input against the date-seed index (seeds such as 20250909 "
                             "and 250909; build it once with `build-index --date-seeds`). Off by default. Results go to "
                             "<out>/date_seeds, at one more bit of margin")
    s.set_defaults(fn=cmd_screen)

    m = sub.add_parser("summary", help="rank a screening run")
    m.add_argument("run_dir")
    m.add_argument("--csv", default=None)
    m.add_argument("--min-tier", type=int, default=3)
    m.add_argument("--top", type=int, default=40)
    m.set_defaults(fn=cmd_summary)

    c = sub.add_parser("coverage", help="what fraction of a run's files offer usable vector, raster or tabular input")
    c.add_argument("run_dir")
    c.add_argument("--csv", default=None)
    c.set_defaults(fn=cmd_coverage)

    x = sub.add_parser("export-workbench", help="write findings-v2 runs (forensic_review_rng/) into a "
                       "workbench project's paper folders; needs the toolkit importable")
    x.add_argument("run_dir", help="a screening run directory (one JSON per file)")
    x.add_argument("project", help="the workbench project root holding the paper folders")
    x.add_argument("--push", action="store_true", help="also push the runs to the local findings database")
    x.add_argument("--dry-run", action="store_true", help="build and validate, write nothing")
    x.add_argument("--only-known-papers", action="store_true",
                   help="export only papers the findings database already holds for this project")
    x.add_argument("--only-with-findings", action="store_true",
                   help="write and push a run only for papers that have a finding (coverage stays in the report)")
    x.add_argument("--europepmc", action="store_true",
                   help="RUN_DIR is a `rngdetect europepmc` table run: create each article's paper folder "
                        "(XML, metadata.json, provenance) from the corpus shards and write its rng run")
    x.add_argument("--pmcids", default=None, help="(--europepmc) file with one PMCID per line; default: "
                   "every article with a hit")
    x.add_argument("--verdicts", default=None, help="(--europepmc) verdict CSV exported by the HTML table "
                   "reviewer; written as run-scoped reviews (review.json)")
    x.add_argument("--corpus", default=None, help="(--europepmc) shard folder (default: the run's corpus)")
    x.add_argument("--pmc-sheets", nargs="+", default=None, metavar="SHEETS_RUN",
                   help="(--europepmc) `rngdetect pmc-sheets` run dir(s): their spreadsheet hits join the same "
                        "papers (file copied to <paper>/supplementary/, rows anchored by cell)")
    x.add_argument("--pmc-pdfs", nargs="+", default=None, metavar="PDFS_RUN",
                   help="(--europepmc) `rngdetect pmc-pdfs` run dir(s): each article with a tier 1-2 PDF hit gets "
                        "its screened PDF saved in the paper folder and figure findings anchored by page and box")
    x.add_argument("--file-runs", nargs="+", default=None, metavar="FILESET_RUN",
                   help="(--europepmc) `rngdetect fileset` run dir(s) over archive members (e.g. runs/archives_screen): "
                        "handled like sheet runs")
    x.add_argument("--no-table-hits", action="store_true",
                   help="(--europepmc) leave the table run's own hits out (it only supplies article XML): "
                        "for a project of PDF findings only")
    x.add_argument("--triage", default=None, help="(--europepmc) table review CSV (triage, pmcid, note): "
                   "each paper's triage verdict is added to its table rows' notes, never as a review decision")
    x.add_argument("--jobs", type=int, default=8, help="(--europepmc) shard readers")
    x.set_defaults(fn=cmd_export_workbench)

    rk = sub.add_parser("replay-kits", help="write and check the standalone replay kit "
                        "(forensic_review_rng/replay/) of every Europe PMC paper folder in PROJECT")
    rk.add_argument("project")
    rk.add_argument("--europepmc", required=True, help="the `rngdetect europepmc` table run the folders came from")
    rk.add_argument("--pmc-sheets", nargs="+", default=None, metavar="SHEETS_RUN", help="spreadsheet runs, as for the export")
    rk.add_argument("--only", default=None, help="file of folder names or PMCIDs to restrict to")
    rk.add_argument("--no-check", action="store_true", help="write the kits without running them")
    rk.set_defaults(fn=cmd_replay_kits)

    ep = sub.add_parser("europepmc", help="screen the tables of a local Europe PMC JATS dump (GPU)")
    ep.add_argument("--out", required=True)
    ep.add_argument("--corpus", default=None, help="folder of *.xml.gz shards (default: the 2026-07-25 dump)")
    ep.add_argument("--shards", default=None, help="comma-separated shard names (default: all)")
    ep.add_argument("--shard-list", default=None, help="file with one shard name per line")
    ep.add_argument("--jobs", type=int, default=None, help="CPU workers (default: half the CPUs minus 2)")
    ep.add_argument("--nice", type=int, default=10)
    ep.add_argument("--index", type=Path, default=None, help="stream index (e.g. a decoy index)")
    ep.add_argument("--margin-bits", type=float, default=None,
                    help="evidence margin beyond the search size (default 36: corpus-wide chance hits < ~1/1000)")
    ep.add_argument("--max-articles", type=int, default=0, help="per shard, for quick tests (0 = all)")
    ep.add_argument("--cpu", action="store_true", help="no GPU: fingerprint matching only (no coarse scan)")
    ep.add_argument("--date-seeds", action="store_true", help="after the main pass, screen the same input against the date-seed index (seeds such as 20250909 "
                             "and 250909; build it once with `build-index --date-seeds`). Off by default. Results go to "
                             "<out>/date_seeds, at one more bit of margin")
    ep.set_defaults(fn=cmd_europepmc)

    ps = sub.add_parser("pmc-sheets", help="screen supplementary spreadsheets in the shared PMC OA mirror (GPU)")
    ps.add_argument("--out", required=True)
    ps.add_argument("--mirror", default=None, help="mirror root (default /media/dan/24tb/corpora/pmc_oa; read only)")
    ps.add_argument("--pmcids", default=None, help="file with one PMCID per line (a pilot or targeted list)")
    ps.add_argument("--jobs", type=int, default=None, help="CPU workers (default: half the CPUs minus 2)")
    ps.add_argument("--nice", type=int, default=10)
    ps.add_argument("--index", type=Path, default=None, help="stream index (e.g. a decoy index)")
    ps.add_argument("--margin-bits", type=float, default=None, help="evidence margin (default 36)")
    ps.add_argument("--max-rows", type=int, default=None, help="rows read per sheet (default 100000)")
    ps.add_argument("--file-timeout", type=int, default=None, help="seconds per file (default 120)")
    ps.add_argument("--cpu", action="store_true", help="no GPU: fingerprint matching only")
    ps.add_argument("--ext", default=None, help="only these file types, comma-separated (e.g. xls)")
    ps.add_argument("--date-seeds", action="store_true", help="after the main pass, screen the same input against the date-seed index (seeds such as 20250909 "
                             "and 250909; build it once with `build-index --date-seeds`). Off by default. Results go to "
                             "<out>/date_seeds, at one more bit of margin")
    ps.add_argument("--column-pairs", action="store_true",
                    help="also screen differences and ratios of neighbouring spreadsheet columns: one column that is another "
                         "plus, or times, generated noise (sources/column_pairs.py). More sequences per sheet, so slower")
    ps.set_defaults(fn=cmd_pmc_sheets)

    fs = sub.add_parser("fileset", help="screen the data and table files of a folder of paper folders (GPU); "
                                        "ordered data only: see `screen` for raster plots")
    fs.add_argument("roots", nargs="+", help="folders whose subfolders are papers")
    fs.add_argument("--out", required=True)
    fs.add_argument("--jobs", type=int, default=None, help="CPU workers (default: half the CPUs minus 2)")
    fs.add_argument("--nice", type=int, default=10)
    fs.add_argument("--index", type=Path, default=None, help="stream index (e.g. the VBA or a decoy index)")
    fs.add_argument("--margin-bits", type=float, default=None, help="evidence margin (default 30)")
    fs.add_argument("--file-timeout", type=int, default=None, help="seconds per file (default 120)")
    fs.add_argument("--cpu", action="store_true", help="no GPU: fingerprint matching only")
    fs.add_argument("--ext", default=None, help="only these file types, comma-separated (e.g. sav,docx)")
    fs.add_argument("--cache-list", action="store_true",
                    help="list the files once and reuse the list (in <out>/file_lists/) on restarts and size tiers")
    fs.add_argument("--min-bytes", type=int, default=0, help="only files at least this large")
    fs.add_argument("--max-bytes", type=int, default=None,
                    help="only files smaller than this (run big files with fewer --jobs: parse memory grows with size)")
    fs.add_argument("--done-from", action="append", default=None, metavar="RUN_DIR",
                    help="an earlier run dir whose finished files are skipped (repeatable): go on in a new --out "
                         "when the old one's folder is full")
    fs.add_argument("--date-seeds", action="store_true", help="after the main pass, screen the same input against the date-seed index (seeds such as 20250909 "
                             "and 250909; build it once with `build-index --date-seeds`). Off by default. Results go to "
                             "<out>/date_seeds, at one more bit of margin")
    fs.add_argument("--column-pairs", action="store_true",
                    help="also screen differences and ratios of neighbouring spreadsheet columns: one column that is another "
                         "plus, or times, generated noise (sources/column_pairs.py). More sequences per sheet, so slower")
    fs.set_defaults(fn=cmd_fileset)
    from .corpus import arxiv_src
    ax = sub.add_parser("arxiv-src", help="arXiv stage A: TeX tables, plotted numbers in the TeX and data files of "
                                          "the arXiv source packages (local HF Parquet shards; GPU)")
    ax.add_argument("--out", required=True)
    ax.add_argument("--corpus", default=str(arxiv_src.DEFAULT_CORPUS), help="folder of train-*.parquet shards (read only)")
    ax.add_argument("--shards", default=None, help="comma-separated shard numbers or names (e.g. 0,100,train-00200)")
    ax.add_argument("--shard-list", default=None, help="file of shard numbers or names")
    ax.add_argument("--jobs", type=int, default=None, help="CPU workers (default: half the CPUs minus 2)")
    ax.add_argument("--nice", type=int, default=10)
    ax.add_argument("--index", type=Path, default=None)
    ax.add_argument("--margin-bits", type=float, default=arxiv_src.MARGIN)
    ax.add_argument("--max-papers", type=int, default=0, help="papers per shard (0: all; for tests)")
    ax.add_argument("--file-timeout", type=int, default=arxiv_src.FILE_TIMEOUT, help="seconds per data file")
    ax.add_argument("--cpu", action="store_true", help="no GPU: fingerprint matching only")
    ax.add_argument("--date-seeds", action="store_true", help="after the main pass, screen the same input against the date-seed index (seeds such as 20250909 "
                             "and 250909; build it once with `build-index --date-seeds`). Off by default. Results go to "
                             "<out>/date_seeds, at one more bit of margin")
    ax.add_argument("--column-pairs", action="store_true",
                    help="also screen differences and ratios of neighbouring columns of tables and data files: one column "
                         "that is another plus, or times, generated noise (sources/column_pairs.py)")
    ax.set_defaults(fn=cmd_arxiv_src)

    from .corpus import pmc_pdfs
    pp = sub.add_parser("pmc-pdfs", help="phase 3a: stream PMC open-access PDFs, screen their vector plot "
                                          "markers, delete each PDF after its unit (GPU)")
    pp.add_argument("--out", required=True)
    pp.add_argument("--fraction", type=float, default=0.01, help="share of articles, chosen by PMCID hash (default 0.01)")
    pp.add_argument("--pmcids", default=None, help="file of PMCIDs to screen instead of a fraction")
    pp.add_argument("--jobs", type=int, default=4)
    pp.add_argument("--unit-articles", type=int, default=pmc_pdfs.UNIT_ARTICLES)
    pp.add_argument("--nice", type=int, default=10)
    pp.add_argument("--index", type=Path, default=None)
    pp.add_argument("--margin-bits", type=float, default=pmc_pdfs.MARGIN)
    pp.add_argument("--mirror", default=str(pmc_pdfs.MIRROR), help="PMC OA mirror: its bucket inventory gives the article list")
    pp.add_argument("--metadata", choices=("auto", "bucket", "mirror"), default="auto",
                    help="where each article's record (PDF link, MD5) is read: auto (default: the mirror's copy, "
                         "the bucket while the mirror disk is slow), mirror (always the mirror first) or bucket")
    pp.add_argument("--fetch-threads", type=int, default=pmc_pdfs.FETCH_THREADS, help="downloads at once per worker")
    pp.add_argument("--no-save-values", action="store_true",
                    help="don't write every extracted sequence to <out>/values/<unit>.parquet (data-reuse scans)")
    pp.add_argument("--cpu", action="store_true")
    pp.set_defaults(fn=cmd_pmc_pdfs)

    rt = sub.add_parser("review-tables", help="build a standalone HTML reviewer for a Europe PMC table run")
    rt.add_argument("--run", required=True, help="output folder of `rngdetect europepmc`")
    rt.add_argument("--triage", default=None, help="per-article triage CSV (triage, pmcid, note)")
    rt.add_argument("--context", default=None, help="article context JSON (default: RUN/review_context.json)")
    rt.add_argument("--corpus", default=None, help="folder of *.xml.gz shards (default: the 2026-07-25 dump)")
    rt.add_argument("--out", default=None, help="HTML file (default: RUN_reviewer.html)")
    rt.add_argument("--jobs", type=int, default=8)
    rt.set_defaults(fn=cmd_review_tables)

    v = sub.add_parser("verify", help="print reproduction script and comparison table for a result JSON")
    v.add_argument("result")
    v.add_argument("--hit", type=int, default=None)
    v.add_argument("--min-tier", type=int, default=3)
    v.add_argument("--table", action="store_true")
    v.add_argument("--limit", type=int, default=50)
    v.set_defaults(fn=cmd_verify)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
