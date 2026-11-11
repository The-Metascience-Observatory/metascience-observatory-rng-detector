"""Pick the 10k-article pilot for the supplementary-spreadsheet screen (phase 2).

Candidates: articles whose phase 1 manifest (rngdetect_runs/europepmc_tables_v2/manifest) lists at least one
xlsx/xls/xlsm/csv/tsv supplement. The sample is
  - every phase 1 hit article that has a spreadsheet (cross-check of tables vs sheets),
  - up to OVERSAMPLE articles from the journals of phase 1 hits (journal = the abbreviation in the mirror
    metadata's citation), drawn from a random candidate subset,
  - the rest a random sample stratified by 5-year bucket, proportional to the candidate counts.
Writes runs/pmc_sheets_pilot_pmcids.txt (one PMCID per line) and runs/pmc_sheets_pilot_sample.tsv
(pmcid, year, n_sheets, stratum, journal)."""

import csv
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

MANIFEST = Path("/media/dan/24tb/rngdetect_runs/europepmc_tables_v2/manifest")
MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
REVIEW = Path("runs/europepmc_tables_v2_review.csv")
OUT = Path("runs")
N = 10_000
OVERSAMPLE = 2_000
PROBE = 60_000            # candidates whose metadata is read to find hit-journal articles
SH = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}


def meta(pv):
    num = pv[3:]
    p = MIRROR / f"PMC{num[:2]}" / f"PMC{num[:4]}" / pv / f"{pv}.metadata.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def journal(m):
    c = (m or {}).get("citation") or ""
    j = re.split(r"\.\s+(?:\d{4}|\[)", c)[0].strip()
    return j or None


def main():
    rnd = random.Random(20261108)
    cand = {}
    for f in sorted(glob.glob(str(MANIFEST / "*.jsonl"))):
        for line in open(f):
            d = json.loads(line)
            n = sum(1 for x in d.get("links", []) if (x.get("ext") or "").lower() in SH)
            if n and d.get("pmcid_ver"):
                cand[d["pmcid"]] = (d["pmcid_ver"], d.get("year") or 0, n)
    print(len(cand), "candidates", file=sys.stderr)
    hits = {r["pmcid"] for r in csv.DictReader(open(REVIEW))}
    picked = {}
    hit_j = set()
    for pid in hits:
        num = pid[3:]
        vers = sorted((MIRROR / f"PMC{num[:2]}" / f"PMC{num[:4]}").glob(f"{pid}.*"))
        m = meta(vers[-1].name) if vers else None
        if pid in cand:
            picked[pid] = ("phase1_hit", journal(m))
        hit_j.add(journal(m))
    hit_j.discard(None)
    print(len(picked), "phase 1 hit articles with sheets;", len(hit_j), "hit journals", file=sys.stderr)
    pool = [p for p in cand if p not in picked]
    rnd.shuffle(pool)
    over = 0
    for pid in pool[:PROBE]:
        if over >= OVERSAMPLE:
            break
        j = journal(meta(cand[pid][0]))
        if j in hit_j:
            picked[pid] = ("hit_journal", j)
            over += 1
    print(over, "from hit journals", file=sys.stderr)
    rest = N - len(picked)
    by = defaultdict(list)
    for pid in pool:
        if pid not in picked:
            by[(cand[pid][1] // 5) * 5].append(pid)
    total = sum(len(v) for v in by.values())
    for b, v in sorted(by.items()):
        k = round(rest * len(v) / total)
        for pid in v[:k]:
            picked[pid] = (f"random_{b}", None)
    with open(OUT / "pmc_sheets_pilot_pmcids.txt", "w") as f:
        for pid in sorted(picked):
            f.write(cand[pid][0] + "\n")
    with open(OUT / "pmc_sheets_pilot_sample.tsv", "w") as f:
        f.write("pmcid\tpmcid_ver\tyear\tn_sheets\tstratum\tjournal\n")
        for pid in sorted(picked):
            pv, y, n = cand[pid]
            s, j = picked[pid]
            f.write(f"{pid}\t{pv}\t{y}\t{n}\t{s}\t{j or ''}\n")
    print(len(picked), "picked;", sum(cand[p][2] for p in picked), "sheet files", file=sys.stderr)


if __name__ == "__main__":
    main()
