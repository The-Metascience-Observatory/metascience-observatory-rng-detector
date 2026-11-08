"""Fetch publisher (version-of-record) PDFs for open-access Nature-portfolio DOIs.

    python scripts/fetch_nature_oa.py LIST.csv OUT_DIR [--delay 2]

fetchpdf ranks repository copies (preprints, accepted manuscripts) above the publisher's,
which for these journals gives an author manuscript whose figures are often flattened.
The typeset PDF is what readers see, so for fully open-access Nature journals it is taken
straight from nature.com with one ordinary request per paper. Writes
OUT_DIR/{safe_doi}/{safe_doi}.pdf and a status log OUT_DIR/_fetch_nature.jsonl. A file is
kept only if it is a PDF whose first page carries the article's DOI (rejects SI files).
Resumable: papers with a PDF already present are skipped.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.request
from pathlib import Path

import fitz

UA = {"User-Agent": "rngdetect-testset/0.1 (metascience research)"}


def safe(doi: str) -> str:
    return doi.replace("/", "--")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("out")
    ap.add_argument("--delay", type=float, default=2.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "_fetch_nature.jsonl").open("a")
    rows = list(csv.DictReader(open(a.csv)))
    ok = bad = skip = 0
    for i, r in enumerate(rows, 1):
        doi = r["DOI"].strip().lower()
        d = out / safe(doi)
        pdf = d / f"{safe(doi)}.pdf"
        if pdf.exists():
            skip += 1
            continue
        url = f"https://www.nature.com/articles/{doi.split('/', 1)[1]}.pdf"
        rec = {"doi": doi, "url": url}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
            first = " ".join(doc[i].get_text() for i in range(min(2, doc.page_count))).lower()
            if doi not in first:
                raise ValueError("article DOI not on first pages (supplement?)")
            d.mkdir(exist_ok=True)
            pdf.write_bytes(data)
            meta = {"schema_version": "1.1", "doi": doi, "source": "nature.com version of record",
                    "title": r.get("title"), "journal": r.get("journal"), "year": r.get("year"),
                    "url": f"https://doi.org/{doi}", "metadata_status": "ok"}
            (d / "metadata.json").write_text(json.dumps(meta))
            rec.update(status="ok", bytes=len(data), pages=doc.page_count)
            ok += 1
        except Exception as e:
            rec.update(status="failed", error=f"{type(e).__name__}: {e}"[:200])
            bad += 1
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if i % 50 == 0:
            print(f"{i}/{len(rows)} ok={ok} failed={bad} skipped={skip}", flush=True)
        time.sleep(a.delay)
    print(f"done: ok={ok} failed={bad} skipped={skip}", flush=True)


if __name__ == "__main__":
    main()
