"""Pick a simple random batch of articles with spreadsheet supplements for the phase 2 screen.

Candidates are the same as the pilot's (phase 1 manifest lists at least one xlsx/xls/xlsm/csv/tsv supplement).
Articles already in an earlier list (the pilot, earlier batches) are excluded, so batches never overlap.
Usage: python scripts/pmc_sheets_batch_sample.py NAME N SEED [exclude.txt ...]
Writes runs/pmc_sheets_<NAME>_pmcids.txt and runs/pmc_sheets_<NAME>_sample.tsv (pmcid, pmcid_ver, year, n_sheets)."""

import glob
import json
import random
import sys
from pathlib import Path

MANIFEST = Path("/media/dan/24tb/rngdetect_runs/europepmc_tables_v2/manifest")
SH = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}


def main():
    name, n, seed, *excl = sys.argv[1:]
    done = set()
    for f in excl:
        done |= {l.strip().split(".")[0] for l in open(f) if l.strip()}
    cand = {}
    for f in sorted(glob.glob(str(MANIFEST / "*.jsonl"))):
        for line in open(f):
            d = json.loads(line)
            k = sum(1 for x in d.get("links", []) if (x.get("ext") or "").lower() in SH)
            if k and d.get("pmcid_ver") and d["pmcid"] not in done:
                cand[d["pmcid"]] = (d["pmcid_ver"], d.get("year") or 0, k)
    pool = sorted(cand)
    random.Random(int(seed)).shuffle(pool)
    pick = sorted(pool[: int(n)])
    Path(f"runs/pmc_sheets_{name}_pmcids.txt").write_text("".join(cand[p][0] + "\n" for p in pick))
    with open(f"runs/pmc_sheets_{name}_sample.tsv", "w") as fh:
        fh.write("pmcid\tpmcid_ver\tyear\tn_sheets\n")
        for p in pick:
            fh.write(f"{p}\t{cand[p][0]}\t{cand[p][1]}\t{cand[p][2]}\n")
    print(f"{len(cand)} candidates after exclusions; picked {len(pick)}, {sum(cand[p][2] for p in pick)} sheet files",
          file=sys.stderr)


if __name__ == "__main__":
    main()
