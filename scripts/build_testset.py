"""Build the 2,000-paper test set's DOI lists (four strata), sampled at random.

    python scripts/build_testset.py OUT_DIR

Writes OUT_DIR/{stratum}.csv (column DOI plus metadata) and OUT_DIR/manifest.json.
Strata and targets:
  nature_oa  800  Nature-family open-access journals, 2023+, ML/modelling topics (Crossref API)
  retracted  400  Retraction Watch: retracted for data reasons, original paper 2012+ (local CSV)
  arxiv      500  arXiv q-bio / stat.AP / eess.IV / medical cs.LG, 2022+ (arXiv API)
  preprints  300  bioRxiv + medRxiv, 2023+ (bioRxiv API)
Only metadata is fetched here; PDFs are fetched separately with fetchpdf2.
"""
from __future__ import annotations

import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

UA = {"User-Agent": "rngdetect-testset/0.1 (metascience research; metadata only)"}
SEED = 20261107
RW_CSV = "/media/dan/data/metascience_datasets/datasets/retraction-watch-data/retraction_watch.csv"

NATURE_JOURNALS = {          # ISSN -> name; all fully open access
    "2041-1723": "Nature Communications",
    "2398-6352": "npj Digital Medicine",
    "2399-3642": "Communications Biology",
    "2045-2322": "Scientific Reports",
}
NATURE_QUERY = "machine learning deep learning neural network model simulation prediction"

RW_STRONG = ("Falsification/Fabrication of Data", "Falsification/Fabrication of Results",
             "Manipulation of Data", "Manipulation of Results")
RW_WEAK = ("Unreliable Data", "Error in Data", "Results Not Reproducible", "Concerns/Issues about Data")
RW_EXCLUDE = ("Paper Mill", "Computer-Aided Content or Computer-Generated Content")

ARXIV_QUERY = ("cat:q-bio.QM OR cat:q-bio.NC OR cat:q-bio.GN OR cat:stat.AP OR cat:eess.IV "
               "OR (cat:cs.LG AND (abs:clinical OR abs:patients OR abs:medical))")


def get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * 2 ** i)


def nature_oa(n: int, rng: random.Random) -> list[dict]:
    per = n // len(NATURE_JOURNALS)
    out = []
    for issn, name in NATURE_JOURNALS.items():
        pool, cursor = [], "*"
        while len(pool) < 1000:
            q = urllib.parse.urlencode({
                "query.bibliographic": NATURE_QUERY, "rows": 500, "cursor": cursor,
                "filter": "from-pub-date:2023-01-01,type:journal-article",
                "select": "DOI,title,issued"})
            msg = json.loads(get(f"https://api.crossref.org/journals/{issn}/works?{q}"))["message"]
            items = msg["items"]
            if not items:
                break
            pool += items
            cursor = msg["next-cursor"]
            time.sleep(1)
        for it in rng.sample(pool, min(per, len(pool))):
            out.append({"DOI": it["DOI"].lower(), "journal": name,
                        "title": (it.get("title") or [""])[0],
                        "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0]})
        print(f"  {name}: pool {len(pool)}, took {min(per, len(pool))}", flush=True)
    return out


def retracted(n: int, rng: random.Random) -> list[dict]:
    d = pd.read_csv(RW_CSV, low_memory=False)
    d = d[(d["RetractionNature"] == "Retraction") & d["OriginalPaperDOI"].notna()]
    d = d[~d["OriginalPaperDOI"].str.lower().isin(["unavailable", "", "nan"])]
    d = d[pd.to_datetime(d["OriginalPaperDate"], errors="coerce").dt.year >= 2012]
    reason = d["Reason"].fillna("")
    d = d[~reason.apply(lambda r: any(x in r for x in RW_EXCLUDE))]
    reason = d["Reason"].fillna("")
    strong = d[reason.apply(lambda r: any(x in r for x in RW_STRONG))]
    weak = d[reason.apply(lambda r: any(x in r for x in RW_WEAK)) & ~d.index.isin(strong.index)]
    n_strong = min(len(strong), int(n * 0.6))
    pick = pd.concat([strong.sample(n_strong, random_state=SEED),
                      weak.sample(n - n_strong, random_state=SEED)])
    print(f"  strong pool {len(strong)} took {n_strong}; weak pool {len(weak)} took {n - n_strong}")
    return [{"DOI": str(r.OriginalPaperDOI).strip().lower(), "journal": r.Journal,
             "publisher": r.Publisher, "title": r.Title, "year": str(r.OriginalPaperDate)[-9:-5].strip("/ "),
             "reason": r.Reason, "retraction_doi": r.RetractionDOI} for r in pick.itertuples()]


def arxiv(n: int, rng: random.Random) -> list[dict]:
    """Random month windows 2022-2026, a page of results from each."""
    out, seen = [], set()
    months = [(y, m) for y in range(2022, 2027) for m in range(1, 13) if (y, m) <= (2026, 10)]
    rng.shuffle(months)
    for y, m in months:
        if len(out) >= n:
            break
        start = f"{y}{m:02d}010000"
        end = f"{y}{m:02d}282359"
        q = urllib.parse.urlencode({"search_query": f"({ARXIV_QUERY}) AND submittedDate:[{start} TO {end}]",
                                    "start": 0, "max_results": 100})
        root = ET.fromstring(get(f"https://export.arxiv.org/api/query?{q}"))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        rng.shuffle(entries)
        for e in entries[:25]:
            aid = e.find("a:id", ns).text.rsplit("/abs/", 1)[-1].split("v")[0]
            if aid in seen:
                continue
            seen.add(aid)
            out.append({"DOI": f"10.48550/arxiv.{aid}", "journal": "arXiv",
                        "title": " ".join(e.find("a:title", ns).text.split()), "year": y})
        time.sleep(3.5)          # arXiv API etiquette: one request per 3 s
    print(f"  arXiv: {len(out[:n])}")
    return out[:n]


def preprints(n: int, rng: random.Random) -> list[dict]:
    out = []
    for server in ("biorxiv", "medrxiv"):
        want, got, seen = n // 2, [], set()
        while len(got) < want:
            day = date(2023, 1, 1) + timedelta(days=rng.randrange(0, (date(2026, 10, 1) - date(2023, 1, 1)).days))
            url = f"https://api.biorxiv.org/details/{server}/{day}/{day + timedelta(days=1)}/0"
            coll = json.loads(get(url)).get("collection", [])
            coll = [c for c in coll if c.get("version") == "1"]
            rng.shuffle(coll)
            for c in coll[:15]:
                if c["doi"] not in seen and len(got) < want:
                    seen.add(c["doi"])
                    got.append({"DOI": c["doi"].lower(), "journal": server, "title": c.get("title", ""),
                                "year": c.get("date", "")[:4], "category": c.get("category", "")})
            time.sleep(1)
        print(f"  {server}: {len(got)}")
        out += got
    return out


STRATA = [("nature_oa", 800, nature_oa), ("retracted", 400, retracted),
          ("arxiv", 500, arxiv), ("preprints", 300, preprints)]


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "built": date.today().isoformat(), "strata": {}}
    for name, n, fn in STRATA:
        path = out_dir / f"{name}.csv"
        if path.exists():
            print(f"{name}: exists, skipped")
            continue
        print(f"{name}: sampling {n}", flush=True)
        rows = fn(n, random.Random(f"{SEED}-{name}"))
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "DOI", k))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        manifest["strata"][name] = {"target": n, "n": len(rows)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
