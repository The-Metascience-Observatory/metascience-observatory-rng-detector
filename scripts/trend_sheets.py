"""Trend-plus-noise pass over saved spreadsheet values (the corpus screens never ran it).

usage: python scripts/trend_sheets.py VALUES_DIR OUT_DIR [--min-n 20] [--seeds shortlist|all]
                                      [--batch 2000] [--follow] [--limit N]

Reads the value-store units written by scripts/reuse_extract_sheets.py (VALUES_DIR/<unit>.parquet,
done when <unit>.stats.json exists) and runs match/trend.py on the GPU: values = cubic-or-lower
polynomial in the row index + scale * seeded draws. Only sequences with at least --min-n values
(20: shorter ones reach high correlations by chance and cannot reach tier 1), role_hint not jitter,
and the first copy of identical values within a unit. Seeds: the 32 shortlist seeds (default) or
every indexed stream (~33x slower).

Writes per unit OUT_DIR/<unit>.jsonl (one Hit per line, plus pmcid/md5) and OUT_DIR/<unit>.done
(stats). Rerunning resumes. With --follow it keeps waiting for new units while the extraction runs
and stops after 2 hours without new units once no extraction process is left.
Report threshold: the sheet screens' corpus margin (excess_bits >= 36) and tier 1-2; filter later.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rngdetect import config  # noqa: E402
from rngdetect.index.lookup import StreamIndex  # noqa: E402
from rngdetect.match.gpu import get_backend  # noqa: E402
from rngdetect.match.trend import match_trend_many  # noqa: E402
from rngdetect.report.schema import hit_from_trend  # noqa: E402
from rngdetect.sources.model import Provenance, Sequence  # noqa: E402

COLS = ["pmcid", "pdf_md5", "seq", "kind", "locator", "family", "axis", "scope", "role_hint",
        "n", "precision", "key_exact", "values", "extra"]


def load_unit(path: Path, min_n: int) -> tuple[list[Sequence], list[dict], dict]:
    t = pq.read_table(path, columns=COLS).to_pylist()
    st = {"rows": len(t), "long": 0, "dup": 0, "jitter": 0}
    seen, seqs, meta = set(), [], []
    for r in t:
        if r["n"] < min_n:
            continue
        st["long"] += 1
        if r["role_hint"] == "jitter":
            st["jitter"] += 1
            continue
        if r["key_exact"] in seen:
            st["dup"] += 1
            continue
        seen.add(r["key_exact"])
        extra = json.loads(r["extra"]) if r["extra"] else {}
        prov = Provenance(r["kind"] or "tabular", extra.get("file", ""), r["locator"] or "", r["family"] or "",
                          r["axis"] or "column", r["scope"] or "family", None, extra)
        seqs.append(Sequence(np.asarray(r["values"], dtype=np.float64), True, prov,
                             r["precision"] or 1e-6, r["role_hint"] or "unknown"))
        meta.append({"pmcid": r["pmcid"], "md5": r["pdf_md5"], "seq": r["seq"]})
    st["screened"] = len(seqs)
    return seqs, meta, st


def extraction_running() -> bool:
    return subprocess.run(["pgrep", "-f", "reuse_extract_sheets.py"], capture_output=True).returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("values_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--seeds", choices=("shortlist", "all"), default="shortlist")
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many units (testing)")
    a = ap.parse_args()
    os.nice(10)
    vdir, out = Path(a.values_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = StreamIndex(None)
    backend = get_backend(index)
    ids = index.stream_ids_for_seeds(config.SHORTLIST_SEEDS) if a.seeds == "shortlist" else np.arange(index.n_streams)
    run = {"started": time.strftime("%F %T"), "values_dir": str(vdir), "min_n": a.min_n, "seeds": a.seeds,
           "n_streams": int(len(ids)), "index_streams": int(index.n_streams)}
    (out / "run.json").write_text(json.dumps(run, indent=1))
    log = open(out / "run.log", "a")
    n_units = n_seqs = n_hits = 0
    t_start, last_new = time.time(), time.time()
    while True:
        todo = sorted(p.name[:-len(".stats.json")] for p in os.scandir(vdir) if p.name.endswith(".stats.json")
                      and not (out / (p.name[:-len(".stats.json")] + ".done")).exists())
        if not todo:
            if not a.follow or (not extraction_running() and time.time() - last_new > 7200):
                break
            time.sleep(600)
            continue
        last_new = time.time()
        for name in todo:
            t0 = time.time()
            pq_path = vdir / f"{name}.parquet"
            st = {"unit": name}
            hits = []
            if pq_path.exists():
                seqs, meta, s = load_unit(pq_path, a.min_n)
                st.update(s)
                for b in range(0, len(seqs), a.batch):
                    chunk = seqs[b:b + a.batch]
                    for k, h in match_trend_many(chunk, index, ids, backend=backend):
                        d = hit_from_trend(chunk[k], h, index).to_dict()
                        d.update(meta[b + k])
                        hits.append(d)
            st["hits"] = len(hits)
            st["seconds"] = round(time.time() - t0, 2)
            with open(out / f"{name}.jsonl.tmp", "w") as f:
                for d in hits:
                    f.write(json.dumps(d, default=float) + "\n")
            os.replace(out / f"{name}.jsonl.tmp", out / f"{name}.jsonl")
            (out / f"{name}.done").write_text(json.dumps(st))
            n_units += 1
            n_seqs += st.get("screened", 0)
            n_hits += len(hits)
            if n_units % 50 == 0 or hits:
                el = time.time() - t_start
                log.write(f"{time.strftime('%F %T')} {n_units} units, {n_seqs} seqs, {n_hits} hits, "
                          f"{el:.0f} s ({n_seqs / max(el, 1):.0f} seqs/s)\n")
                log.flush()
            if a.limit and n_units >= a.limit:
                return 0
    log.write(f"{time.strftime('%F %T')} finished: {n_units} units, {n_seqs} seqs, {n_hits} hits\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
