"""Command line interface."""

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
    build_index(a.out, seeds=seeds, raw_length=a.length, fp_length=a.length, jobs=a.jobs)


def cmd_matlab_seeds(a):
    from .generators.seeds import default_seeds
    print("\n".join(str(s) for s in default_seeds(a.max_seed)))


def cmd_stata_seeds(a):
    from .generators.seeds import default_seeds
    print("\n".join(str(s) for s in default_seeds(a.max_seed) if s <= 2**31 - 1))


def cmd_extract(a):
    from .sources import registry
    seqs = registry.extract(a.path)
    print(f"{len(seqs)} sequences")
    for s in seqs:
        p = s.provenance
        print(f"{p.source_kind:10s} {p.locator:18s} {p.family:14s} {p.axis:6s} {p.scope:10s} "
              f"role={s.role_hint:8s} n={len(s):5d} ordered={s.ordered} precision={s.precision:g}"
              + (f" calibrated" if s.calibration else ""))


def cmd_screen(a):
    from .screen import screen_file, screen_paths
    if a.gpu:
        from .match.gpu import available
        if not available():
            sys.exit("--gpu requested but PyTorch with CUDA is not available")
    if a.matchers == "auto":       # the paired scan takes ~1-2 min per raster family on the CPU, seconds on the GPU
        a.matchers = "ordered,sorted,trend,paired" if a.gpu else "ordered,sorted,trend"
        if not a.gpu:
            print("note: paired (x, y) matching for raster scatters runs with --gpu "
                  "(or add it on the CPU with --matchers ordered,sorted,trend,paired)", file=sys.stderr)
    if a.out is None:
        for p in a.inputs:
            res = screen_file(p, a.index, a.deep, a.gpu, tuple(a.matchers.split(",")))
            print(json.dumps(res, indent=1 if a.verbose else None)[:20000] if a.verbose else _brief(res))
    else:
        screen_paths(a.inputs, a.out, jobs=a.jobs, index_dir=a.index, deep=a.deep, nice=a.nice, gpu=a.gpu,
                     matchers=tuple(a.matchers.split(",")))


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


def cmd_export_workbench(a):
    if a.europepmc:
        from .report.workbench import export_europepmc
        rep = export_europepmc(Path(a.run_dir), Path(a.project),
                               pmcids=Path(a.pmcids) if a.pmcids else None,
                               verdicts=Path(a.verdicts) if a.verdicts else None,
                               corpus=Path(a.corpus) if a.corpus else None, jobs=a.jobs,
                               push=a.push, dry_run=a.dry_run)
        short = {k: v for k, v in rep.items() if k != "papers"}
        short["papers"] = rep["papers"][:20]
        print(json.dumps(short, indent=1))
        return
    from .report.workbench import export
    rep = export(Path(a.run_dir), Path(a.project), push=a.push, dry_run=a.dry_run,
                 only_known_papers=a.only_known_papers)
    short = {k: v for k, v in rep.items() if k not in ("unmapped_files", "papers_with_findings")}
    short["papers_with_findings"] = rep["papers_with_findings"][:20]
    print(json.dumps(short, indent=1))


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
    b.add_argument("--length", type=int, default=config.RAW_LENGTH)
    b.add_argument("--jobs", type=int, default=8)
    b.set_defaults(fn=cmd_build_index)

    ms = sub.add_parser("matlab-seeds", help="print the seed list for scripts/matlab_export_randn.m")
    ms.add_argument("--max-seed", type=int, default=1023)
    ms.set_defaults(fn=cmd_matlab_seeds)

    ss = sub.add_parser("stata-seeds", help="print the seed list for scripts/stata_export_rnormal.do")
    ss.add_argument("--max-seed", type=int, default=1023)
    ss.set_defaults(fn=cmd_stata_seeds)

    e = sub.add_parser("extract", help="list the sequences an input yields (no matching)")
    e.add_argument("path")
    e.set_defaults(fn=cmd_extract)

    s = sub.add_parser("screen", help="screen files or folders")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", default=None, help="write one JSON per file here (enables parallel, resumable runs)")
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                   help="worker processes (default: half the CPUs, leaving the rest for other work)")
    s.add_argument("--nice", type=int, default=10, help="scheduling niceness for workers (0 = normal priority)")
    s.add_argument("--index", type=Path, default=None)
    s.add_argument("--deep", action="store_true", help="order-free and coarse matching against every indexed seed (slow on CPU; use with --gpu)")
    s.add_argument("--gpu", action="store_true", help="propose order-free and coarse candidates on a CUDA GPU (PyTorch); "
                   "verification stays on the CPU. With --deep each worker holds ~1.4 GB of GPU memory, so use fewer --jobs")
    s.add_argument("--matchers", default="auto",
                   help="comma-separated passes to run: ordered, sorted, trend (trend plus noise), "
                        "paired (x, y scatter points without drawing order, e.g. raster images). "
                        "auto (default): all four with --gpu, the first three without")
    s.add_argument("-v", "--verbose", action="store_true")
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
    x.add_argument("--europepmc", action="store_true",
                   help="RUN_DIR is a `rngdetect europepmc` table run: create each article's paper folder "
                        "(XML, metadata.json, provenance) from the corpus shards and write its rng run")
    x.add_argument("--pmcids", default=None, help="(--europepmc) file with one PMCID per line; default: "
                   "every article with a hit")
    x.add_argument("--verdicts", default=None, help="(--europepmc) verdict CSV exported by the HTML table "
                   "reviewer; written as run-scoped reviews (review.json)")
    x.add_argument("--corpus", default=None, help="(--europepmc) shard folder (default: the run's corpus)")
    x.add_argument("--jobs", type=int, default=8, help="(--europepmc) shard readers")
    x.set_defaults(fn=cmd_export_workbench)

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
