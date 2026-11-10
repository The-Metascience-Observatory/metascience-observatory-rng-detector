"""Fetch the article PDF for each workbench paper folder that has none.

A Europe PMC table hit is exported (`export-workbench --europepmc`) with the
article XML and its supplements but not the PDF, so the review pages could
not show the paper as published beside the cells. This fills the gap from
the PMC Open Access dataset on AWS (`pmc-oa-opendata`, public, no key): the
folder's `<slug>.provenance.json` names the versioned PMCID, the bucket's
per-article JSON names the PDF and its MD5, and the file is written only if
the MD5 matches. Europe PMC's and PMC's own PDF links refuse scripts (bot
challenge), the bucket does not.

    python scripts/fetch_pmc_pdfs.py <project folder> [--dry-run]

Writes `<slug>.pdf` (atomically) and `<slug>.pdf_source.json` (where it came
from, its MD5, when). A folder that already has a PDF, or whose article is
not in the open-access set, is left alone and reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
UA = "metascience-observatory-rngdetect/0.1 (PMC OA PDF fetch)"


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _s3_to_https(s3: str) -> tuple[str, str | None]:
    """`s3://pmc-oa-opendata/K?md5=H` -> (https URL, H)."""
    path, _, query = s3.removeprefix("s3://pmc-oa-opendata/").partition("?")
    md5 = query.removeprefix("md5=") if query.startswith("md5=") else None
    return f"{BUCKET}/{path}", md5


def fetch_one(folder: Path, dry_run: bool) -> str:
    slug = folder.name
    if any(folder.glob("*.pdf")):
        return "has_pdf"
    prov_path = folder / f"{slug}.provenance.json"
    if not prov_path.is_file():
        return "no_provenance"
    prov = json.loads(prov_path.read_text())
    pmcid = prov.get("pmcid_ver") or prov.get("pmcid")
    if not pmcid:
        return "no_pmcid"
    if "." not in pmcid:
        pmcid += ".1"
    try:
        meta = json.loads(_get(f"{BUCKET}/{pmcid}/{pmcid}.json"))
    except urllib.error.HTTPError as e:
        return f"not_in_oa_set ({e.code})"
    if not meta.get("pdf_url"):
        return "oa_record_without_pdf"
    url, md5 = _s3_to_https(meta["pdf_url"])
    if dry_run:
        return f"would_fetch {url}"
    data = _get(url, timeout=180)
    got = hashlib.md5(data).hexdigest()
    if md5 and got != md5:
        return f"md5_mismatch ({got} != {md5})"
    if not data.startswith(b"%PDF"):
        return "not_a_pdf"
    target = folder / f"{slug}.pdf"
    tmp = target.with_suffix(".pdf.part")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    (folder / f"{slug}.pdf_source.json").write_text(json.dumps({
        "source": "pmc_oa_opendata",
        "pmcid": pmcid,
        "url": url,
        "md5": got,
        "bytes": len(data),
        "license_code": meta.get("license_code"),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2) + "\n")
    return "fetched"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", type=Path, help="folder holding one subfolder per paper")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    counts: dict[str, int] = {}
    for folder in sorted(p for p in a.project.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        try:
            status = fetch_one(folder, a.dry_run)
        except Exception as e:  # network: report and carry on
            status = f"error ({type(e).__name__}: {e})"
        key = status.split(" ")[0]
        counts[key] = counts.get(key, 0) + 1
        if key != "has_pdf":
            print(f"{folder.name}: {status}", flush=True)
        time.sleep(0.2)
    print(json.dumps(counts, sort_keys=True))
    return 0 if not any(k in counts for k in ("error", "md5_mismatch", "not_a_pdf")) else 1


if __name__ == "__main__":
    sys.exit(main())
