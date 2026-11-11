"""List the articles of a sheets fetch whose spreadsheet files are all on disk, so screening can start
while the fetch is still running.

An article is ready when every spreadsheet object in its mirror metadata (media_urls) is either present
as a finished file (the mirror renames `.part-*` downloads only after the md5 check) or recorded in the
fetch run's failures.tsv (e.g. skipped over the size cap). Articles listed in any --exclude file (earlier
parts) are left out, so successive parts never overlap.
Usage: python scripts/pmc_sheets_ready.py RUN_DIR PMCIDS OUT [--exclude f1 f2 ...]"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
SH = (".xlsx", ".xlsm", ".xls", ".csv", ".tsv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("pmcids", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    skip = set()
    for f in a.exclude:
        skip |= {l.strip() for l in open(f) if l.strip()}
    failed = set()
    ft = a.run_dir / "failures.tsv"
    if ft.exists():
        for line in open(ft):
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 1:
                failed.add(parts[1])
    def state(pv):
        num = pv[3:]
        d = MIRROR / f"PMC{num[:2]}" / f"PMC{num[:4]}" / pv
        try:
            meta = json.loads((d / f"{pv}.metadata.json").read_text())
        except Exception:
            return "no_meta"
        names = [Path(urlparse(u).path).name for u in meta.get("media_urls") or []]
        want = [n for n in names if n.lower().endswith(SH)]
        if not want:
            return "ready"
        try:
            have = set(os.listdir(d))                  # one directory read instead of a stat per file
        except OSError:
            return "waiting"
        return "ready" if all(n in have or f"{pv}/{n}" in failed for n in want) else "waiting"

    todo = [l.strip() for l in open(a.pmcids) if l.strip() and l.strip() not in skip]
    ready, waiting, missing_meta = [], 0, 0
    with ThreadPoolExecutor(a.threads) as ex:          # I/O bound: overlap the disk round-trips
        for i, (pv, st) in enumerate(zip(todo, ex.map(state, todo, chunksize=64)), 1):
            if st == "ready":
                ready.append(pv)
            elif st == "waiting":
                waiting += 1
            else:
                missing_meta += 1
            if i % 10000 == 0:
                print(f"  {i}/{len(todo)} checked, {len(ready)} ready", flush=True)
    a.out.write_text("".join(p + "\n" for p in ready))
    print(f"{len(ready)} ready, {waiting} waiting, {missing_meta} without metadata")


if __name__ == "__main__":
    main()
