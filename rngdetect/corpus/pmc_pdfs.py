"""Phase 3a: vector plot markers in PMC open-access article PDFs, streamed (`rngdetect pmc-pdfs`).

Each unit is a batch of articles. Its worker downloads the batch's PDFs from the public
`pmc-oa-opendata` bucket (HTTPS, MD5-checked) into a per-unit spool folder, extracts vector plot
markers from each with `pdf_vector` (the same isolated per-file parse as `rngdetect fileset`), and
deletes the PDFs once the unit is matched, except those of articles with tier 1-2 hits, which are
kept in <run>/hit_pdfs/ for the export (they go into the paper folder). Every hit also carries the
PMCID, URL and MD5.

The article list comes from the bucket inventory the image-analysis mirror keeps
(`<mirror>/_inventory/<date>/*.csv.gz`, metadata keys only): latest version per PMCID. A fraction is
chosen by a hash of the PMCID, so a 1% pilot is a fixed, reproducible set that a larger run contains.
The PDF link comes from the mirrored `metadata.json` when present, else from the bucket's JSON.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from .europepmc import run_units
from .fileset import parse_file
from .pmc_sheets import FILE_TIMEOUT

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"   # RNGDETECT_PDF_BUCKET overrides (tests: a file:// folder)
UA = "metascience-observatory-rngdetect/0.1 (PMC OA PDF screen)"
MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
SPOOL = Path.home() / ".cache" / "rngdetect" / "pdf_spool"
UNIT_ARTICLES = 25
MAX_PDF_BYTES = 100_000_000
FETCH_THREADS = 4
MARGIN = 36.0
HIT_PDFS = "hit_pdfs"     # <run>/hit_pdfs/<PMCID.v>.pdf: the PDFs of articles with tier 1-2 hits, kept


def in_sample(pmcid: str, fraction: float) -> bool:
    """Deterministic: the same PMCIDs for a given fraction, and a smaller fraction's set is contained."""
    h = int.from_bytes(hashlib.sha1(pmcid.encode()).digest()[:8], "big")
    return h < fraction * 2 ** 64


def article_list(out_dir: Path, mirror: Path = MIRROR, fraction: float = 1.0,
                 pmcids: set[str] | None = None) -> list[str]:
    """Versioned PMCIDs (latest version of each), cached in <out>/articles.txt."""
    cache = out_dir / "articles.txt"
    if cache.exists():
        return cache.read_text().split()
    inv = sorted((mirror / "_inventory").iterdir())[-1]
    latest: dict[str, int] = {}
    for f in sorted(inv.glob("*.csv.gz")):
        with gzip.open(f, "rt") as fh:
            for row in csv.reader(fh):
                key = row[1]
                if not key.startswith("metadata/"):
                    continue
                pid, _, ver = key.removeprefix("metadata/").removesuffix(".json").partition(".")
                if pmcids is not None:
                    if pid not in pmcids:
                        continue
                elif not in_sample(pid, fraction):
                    continue
                v = int(ver or 1)
                if v > latest.get(pid, 0):
                    latest[pid] = v
    ids = sorted(f"{p}.{v}" for p, v in latest.items())
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text("\n".join(ids) + "\n")
    tmp.replace(cache)
    return ids


def _get(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _get_retry(url: str, timeout: float, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            return _get(url, timeout)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or i == tries - 1:
                raise
        except Exception:  # noqa: BLE001  network: back off and retry
            if i == tries - 1:
                raise
        time.sleep(2 * 4 ** i)
    raise RuntimeError("unreachable")


def _metadata(pmcid_v: str, mirror: Path) -> dict:
    pid = pmcid_v.split(".")[0]
    local = mirror / pid[:5] / pid[:7] / pmcid_v / f"{pmcid_v}.metadata.json"
    try:
        return json.loads(local.read_text())
    except (OSError, ValueError):
        return json.loads(_get_retry(f"{_bucket()}/metadata/{pmcid_v}.json", 60))


def _s3_to_https(s3: str) -> tuple[str, str | None]:
    path, _, query = s3.removeprefix("s3://pmc-oa-opendata/").partition("?")
    md5 = query.removeprefix("md5=") if query.startswith("md5=") else None
    return f"{_bucket()}/{path}", md5


def _bucket() -> str:
    return os.environ.get("RNGDETECT_PDF_BUCKET", BUCKET).rstrip("/")


def fetch(pmcid_v: str, folder: Path, mirror: Path) -> dict:
    """Download one article's PDF into `folder`. Returns a record with 'status' and, when fetched, 'path'."""
    rec: dict = {"pmcid": pmcid_v}
    t0 = time.time()
    try:
        meta = _metadata(pmcid_v, mirror)
        if meta.get("is_historical_ocr"):
            rec["status"] = "skipped_ocr_scan"
            return rec
        if not meta.get("pdf_url"):
            rec["status"] = "no_pdf"
            return rec
        url, md5 = _s3_to_https(meta["pdf_url"])
        rec.update(url=url, md5=md5)
        data = _get_retry(url, 300)
        rec["bytes"] = len(data)
        if md5 and hashlib.md5(data).hexdigest() != md5:
            rec["status"] = "md5_mismatch"
        elif not data.startswith(b"%PDF"):
            rec["status"] = "not_a_pdf"
        elif len(data) > MAX_PDF_BYTES:
            rec["status"] = f"skipped_over_{MAX_PDF_BYTES // 1_000_000}MB"
        else:
            p = folder / f"{pmcid_v}.pdf"
            p.write_bytes(data)
            rec["status"], rec["path"] = "fetched", str(p)
    except urllib.error.HTTPError as e:
        rec["status"] = f"http_{e.code}"
    except Exception as e:  # noqa: BLE001
        rec["status"] = f"fetch_error: {type(e).__name__}: {e}"[:200]
    rec["fetch_seconds"] = round(time.time() - t0, 2)
    return rec


SUM_KEYS = ("files", "bytes", "sequences", "eligible", "coarse", "rows_skipped", "seqs_skipped_budget",
            "seqs_truncated", "values_skipped_budget")


def parse_unit(task: tuple) -> dict:
    """Fetch and parse one batch of article PDFs (a CPU worker). PDFs with sequences worth matching stay
    in the unit's spool folder for `_unit_done` (which keeps those with hits); all others are deleted here."""
    name, ids, mirror, spool, timeout = task
    t0 = time.time()
    folder = Path(spool) / name
    st: dict = {"shard": name, "articles": len(ids), "files": 0, "bytes": 0, "sequences": 0, "eligible": 0,
                "coarse": 0, "by_kind": {}, "errors": [], "fetch": {}, "per_article": []}
    seqs: list = []
    try:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        with ThreadPoolExecutor(FETCH_THREADS) as ex:
            recs = list(ex.map(lambda i: fetch(i, folder, Path(mirror)), ids))
        st["fetch_seconds"] = round(time.time() - t0, 2)
        for rec in recs:
            key = rec["status"].split(":")[0]
            st["fetch"][key] = st["fetch"].get(key, 0) + 1
            if rec["status"] == "fetched":
                r = parse_file((name, rec["pmcid"], rec["path"], config.SHEET_MAX_ROWS, timeout))
                s = r["stats"]
                for k in SUM_KEYS:
                    st[k] = st.get(k, 0) + s.get(k, 0)
                for k, v in s.get("by_kind", {}).items():
                    st["by_kind"][k] = st["by_kind"].get(k, 0) + v
                if s.get("errors"):
                    st["errors"] += [f"{rec['pmcid']}: {e}" for e in s["errors"]][:3]
                if s.get("error"):            # a parse failure costs this article, not the unit
                    st["errors"].append(f"{rec['pmcid']}: {s['error']}"[:300])
                    rec["parse_error"] = s["error"][:300]
                rec.update(sequences=s.get("sequences", 0), eligible=s.get("eligible", 0),
                           parse_seconds=s.get("parse_seconds"))
                for q in r["seqs"]:          # the spool path is gone after this unit: cite the source
                    q[3]["file"] = rec["url"]
                    ex_ = q[3].setdefault("extra", {})
                    ex_.update({"file": rec["url"], "pdf_md5": rec["md5"], "pmcid": rec["pmcid"],
                                "paper": rec["pmcid"]})
                seqs += r["seqs"]
                path = Path(rec.pop("path"))
                if not r["seqs"]:
                    path.unlink(missing_ok=True)
            st["per_article"].append(rec)
        failed = [r for r in recs if r["status"].startswith(("fetch_error", "http_5"))]
        if len(failed) > len(ids) // 2:                 # network down: no .done, so a rerun retries the unit
            st["error"] = f"{len(failed)}/{len(ids)} downloads failed, e.g. {failed[0]['status']}"
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    if "error" in st or not seqs:
        shutil.rmtree(folder, ignore_errors=True)
    st["parse_seconds"] = round(time.time() - t0, 2)
    return {"shard": name, "stats": st, "seqs": seqs}


def run(out_dir: Path, fraction: float = 0.01, pmcids: set[str] | None = None, jobs: int = 4,
        index_dir: Path | None = None, margin: float = MARGIN, gpu: bool = True, nice: int = 10,
        mirror: Path = MIRROR, spool: Path = SPOOL, timeout: int = FILE_TIMEOUT,
        unit_articles: int = UNIT_ARTICLES, log=print) -> dict:
    out_dir = Path(out_dir)
    ids = article_list(out_dir, mirror, fraction, pmcids)
    spool = Path(spool) / out_dir.resolve().name
    shutil.rmtree(spool, ignore_errors=True)            # left over from a killed run
    spool.mkdir(parents=True, exist_ok=True)
    units = []
    for i in range(0, len(ids), unit_articles):
        name = f"u{i // unit_articles:06d}"
        units.append((name, (name, ids[i:i + unit_articles], str(mirror), str(spool), timeout)))
    info = {"corpus": "pmc-oa-opendata PDFs (vector plot markers)", "source": "pmc pdfs",
            "mirror": str(mirror), "fraction": None if pmcids else fraction, "n_articles": len(ids),
            "unit_articles": unit_articles, "file_timeout": timeout}
    keep = out_dir / HIT_PDFS
    keep.mkdir(parents=True, exist_ok=True)

    def _unit_done(shard: str, st: dict, hits: list[dict]) -> None:
        """Keep the PDF of every article with a tier 1-2 hit (MD5 already checked), drop the rest."""
        folder = spool / shard
        for pid in sorted({(h.get("context") or {}).get("pmcid") for h in hits if h.get("tier", 3) <= 2} - {None}):
            src = folder / f"{pid}.pdf"
            if src.exists():
                shutil.move(str(src), keep / f"{pid}.pdf")
        shutil.rmtree(folder, ignore_errors=True)

    try:
        return run_units(out_dir, units, parse_unit, "pdfs", info, jobs=jobs, index_dir=index_dir,
                         margin=margin, gpu=gpu, nice=nice, log=log, on_unit_done=_unit_done)
    finally:
        shutil.rmtree(spool, ignore_errors=True)
