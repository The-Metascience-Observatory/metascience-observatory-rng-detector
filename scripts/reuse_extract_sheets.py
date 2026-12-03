"""Save the values of the mirror's supplementary spreadsheets for data-reuse scans (no RNG matching).

usage: python scripts/reuse_extract_sheets.py OUT_DIR PMCIDS.txt [PMCIDS.txt ...] [--sample N] [--jobs 6]
                                              [--min-n 8] [--mirror DIR]

Reads the shared PMC OA mirror (read only) the way `rngdetect pmc-sheets` does: the same file types,
size cap, per-file timeout and isolated parse, units of pmc_sheets.UNIT_ARTICLES articles, and the same
caps (a column's first SEQ_MAX_VALUES values, ROW_SEQS_PER_FILE row sequences per file, UNIT_VALUES_MAX
values per unit; what is cut is counted). Writes, per unit:
    OUT_DIR/values/<unit>.parquet      value_store rows (scripts/reuse_scan.py reads them unchanged)
    OUT_DIR/values/<unit>.stats.json   articles, files, bytes, sequences, saved, errors, seconds
`pdf_md5` holds the MD5 of the spreadsheet file, and `locator` is "<file name> | sheet <name>", so a
pair's report says which file. A unit with its .stats.json is done; rerunning resumes. Units run in random order, so a scan of a
part-finished run sees a random sample. If a worker is killed (memory limit) the script exits 1; rerun it:
a unit started twice without finishing is then skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rngdetect.corpus import pmc_sheets as ps  # noqa: E402
from rngdetect.corpus import value_store  # noqa: E402


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def do_unit(task: tuple) -> dict:
    name, article_dirs, out, min_n = task
    out = Path(out)
    t0 = time.time()
    att = out / f"{name}.attempts"            # a unit that kills its worker twice is skipped (see main)
    n_att = int(att.read_text() or 0) if att.exists() else 0
    att.write_text(str(n_att + 1))

    def _stopped(*_):                          # a stop of the run (SIGTERM) is not the unit's fault:
        att.write_text(str(n_att))             # undo the count; a memory kill (SIGKILL) still counts
        os._exit(143)
    signal.signal(signal.SIGTERM, _stopped)
    st = {"unit": name, "articles": 0, "with_sheets": 0, "files": 0, "bytes": 0, "sequences": 0, "saved": 0,
          "values": 0, "file_errors": 0, "files_over_cap": 0, "errors": []}
    rows: list[dict] = []
    n_values = 0
    try:
        for ad in article_dirs:
            ad = Path(ad)
            st["articles"] += 1
            files = ps.sheet_files(ad)
            st["with_sheets"] += bool(files)
            for f in files:
                size = f.stat().st_size
                if size > ps.MAX_BYTES:
                    st["files_over_cap"] += 1
                    continue
                st["files"] += 1
                st["bytes"] += size
                found, err = ps.extract_isolated(f, ps.MAX_ROWS, ps.FILE_TIMEOUT)
                if err is not None:
                    st["file_errors"] += 1
                    st["errors"].append(f"{ad.name}/{f.name}: {err}"[:300])
                    continue
                md5 = _md5(f)
                seqs, n_rows = [], 0
                for s in sorted(found, key=lambda q: q.provenance.axis == "row"):   # columns first
                    st["sequences"] += 1
                    if len(s.values) < min_n:
                        continue
                    if s.provenance.axis == "row":
                        n_rows += 1
                        if n_rows > ps.ROW_SEQS_PER_FILE:
                            st["rows_skipped"] = st.get("rows_skipped", 0) + 1
                            continue
                    v = s.values
                    if len(v) > ps.SEQ_MAX_VALUES:
                        v = v[:ps.SEQ_MAX_VALUES]
                        st["seqs_truncated"] = st.get("seqs_truncated", 0) + 1
                    if n_values + len(v) > ps.UNIT_VALUES_MAX:
                        st["values_skipped_budget"] = st.get("values_skipped_budget", 0) + len(v)
                        continue
                    n_values += len(v)
                    prov = s.provenance.to_dict()
                    prov["locator"] = f"{f.name} | {prov.get('locator') or ''}".strip(" |")
                    prov["extra"] = dict(prov.get("extra") or {}, file=f.name)
                    seqs.append({"values": v, "precision": s.precision, "provenance": prov,
                                 "role_hint": getattr(s, "role_hint", None), "calibration": None,
                                 "covariate_label": getattr(s, "covariate_label", None), "matched": False})
                rows.extend(value_store.rows_for({"pmcid": ad.name, "pdf_md5": md5, "url": None}, seqs))
        st["saved"], st["values"] = len(rows), n_values
        if rows:
            value_store.write(out / f"{name}.parquet", rows)
            st["parquet_bytes"] = (out / f"{name}.parquet").stat().st_size
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()[-2000:]
    st["errors"] = st["errors"][:50]
    st["seconds"] = round(time.time() - t0, 2)
    if "error" not in st:
        tmp = out / f"{name}.stats.json.tmp"
        tmp.write_text(json.dumps(st))
        os.replace(tmp, out / f"{name}.stats.json")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("pmcids", type=Path, nargs="+")
    ap.add_argument("--sample", type=int, help="a random sample of this many articles (seed 0)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--mirror", type=Path, default=ps.DEFAULT_MIRROR)
    a = ap.parse_args()
    os.nice(10)
    ids = sorted({l.split()[0] for p in a.pmcids for l in p.read_text().splitlines() if l.strip()})
    if a.sample:
        ids = sorted(random.Random(0).sample(ids, min(a.sample, len(ids))))
    out = a.out_dir / "values"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # The unit list needs a listing of every article folder (minutes on a cold or busy disk),
    # so it is kept beside the results and reused while the article list is the same.
    tag = hashlib.md5("\n".join(ids).encode()).hexdigest()
    cache = a.out_dir / "units.json"
    named = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("ids") == tag and c.get("mirror") == str(a.mirror):
            named = c["units"]
    if named is None:
        named = []
        for sd, arts in ps.list_units(a.mirror, set(ids)):
            arts = [str(x) for x in arts]
            chunks = [arts[i:i + ps.UNIT_ARTICLES] for i in range(0, len(arts), ps.UNIT_ARTICLES)]
            for i, ch in enumerate(chunks):
                named.append([ps.unit_name(sd) if len(chunks) == 1 else f"{ps.unit_name(sd)}_c{i:03d}", ch])
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps({"ids": tag, "mirror": str(a.mirror), "units": named}))
        os.replace(tmp, cache)
    units = [(n, ch, str(out), a.min_n) for n, ch in named]
    todo, gave_up = [], 0
    for u in units:
        if (out / f"{u[0]}.stats.json").exists():
            continue
        att = out / f"{u[0]}.attempts"
        if att.exists() and int(att.read_text() or 0) >= 2:
            gave_up += 1
            continue
        todo.append(u)
    random.Random(0).shuffle(todo)      # random order: a scan part-way through sees a random sample
    if gave_up:
        print(f"{gave_up} units skipped after 2 failed attempts (their .attempts files remain)", flush=True)
    print(f"{len(ids)} articles, {len(units)} units, {len(todo)} to do (listed in {round(time.time() - t0)} s)",
          flush=True)
    (a.out_dir / "run.json").write_text(json.dumps({
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pmcid_files": [str(p) for p in a.pmcids],
        "n_pmcids": len(ids), "sample": a.sample, "n_units": len(units), "min_n": a.min_n, "jobs": a.jobs}, indent=1))
    tot = {"articles": 0, "files": 0, "bytes": 0, "saved": 0, "values": 0, "file_errors": 0, "parquet_bytes": 0}
    done = failed = 0
    t0 = time.time()
    # ProcessPoolExecutor, not mp.Pool: a worker killed by the memory limit raises BrokenProcessPool
    # (exit 1, the launcher reruns and resumes) where Pool would wait for ever
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork"), max_tasks_per_child=None) as pool:
        futs = [pool.submit(do_unit, u) for u in todo]
        for fut in as_completed(futs):
            st = fut.result()
            done += 1
            if "error" in st:
                failed += 1
                print(f"  {st['unit']}: {st['error']}", flush=True)
            for k in tot:
                tot[k] += st.get(k, 0)
            if done % 200 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"{done}/{len(todo)} units, {tot['articles']} articles, {tot['files']} files, "
                      f"{tot['saved']} sequences, {tot['parquet_bytes'] / 1e6:.0f} MB, {failed} failed, "
                      f"{el:.0f} s ({tot['articles'] / max(el, 1):.1f} articles/s)", flush=True)
    print(json.dumps(dict(tot, units=done, failed=failed, seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
