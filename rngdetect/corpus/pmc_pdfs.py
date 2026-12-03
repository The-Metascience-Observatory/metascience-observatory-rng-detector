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
The PDF link comes from the article's record: the mirrored `metadata.json`, or the bucket's copy
(`metadata/<PMCID.v>.json`, on the same kept-open connection as the PDF). The mirror's copy is quicker
while its disk is idle (about 0.1 s less per article) and far slower while the mirror is being written
(2026-11-18: 0.6-2.4 s per read against 0.07 s from the bucket, most of a unit's time). The default,
`metadata="auto"`, reads the mirror and goes to the bucket for the next MIRROR_SKIP articles whenever a read
took longer than MIRROR_SLOW_S.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import http.client
import json
import os
import shutil
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from .europepmc import run_units
from .fileset import parse_file
from . import value_store
from .pmc_sheets import FILE_TIMEOUT

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"   # RNGDETECT_PDF_BUCKET overrides (tests: a file:// folder)
UA = "metascience-observatory-rngdetect/0.1 (PMC OA PDF screen)"
MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
SPOOL = Path.home() / ".cache" / "rngdetect" / "pdf_spool"
UNIT_ARTICLES = 25
MAX_PDF_BYTES = 100_000_000
FETCH_THREADS = 8
MIRROR_SLOW_S = 0.3       # metadata="auto": a mirror read slower than this ...
MIRROR_SKIP = 100         # ... sends this many articles' metadata requests to the bucket
MARGIN = 36.0
VALUES = "values"         # <run>/values/<unit>.parquet: every extracted sequence, for reuse scans (value_store)
HIT_PDFS = "hit_pdfs"     # <run>/hit_pdfs/<PMCID.v>.pdf: the PDFs of articles with tier 1-2 hits, kept


def in_sample(pmcid: str, fraction: float) -> bool:
    """Deterministic: the same PMCIDs for a given fraction, and a smaller fraction's set is contained."""
    h = int.from_bytes(hashlib.sha1(pmcid.encode()).digest()[:8], "big")
    return h < fraction * 2 ** 64


def article_list(out_dir: Path, mirror: Path = MIRROR, fraction: float = 1.0,
                 pmcids: set[str] | None = None) -> list[str]:
    """Versioned PMCIDs (latest version of each), cached in <out>/articles.txt. The selection that made
    the list is kept beside it (articles.json); a run directory is not reused for a different one."""
    cache = out_dir / "articles.txt"
    sel = {"fraction": None if pmcids is not None else fraction,
           "pmcids_sha1": hashlib.sha1("\n".join(sorted(pmcids)).encode()).hexdigest() if pmcids is not None else None}
    sel_file = out_dir / "articles.json"
    if cache.exists():
        if sel_file.exists():
            was = json.loads(sel_file.read_text())
            if was != sel:
                raise ValueError(f"{cache} was made with {was}, this run asks for {sel}: use another --out")
        else:                                   # a list from before the selection was recorded
            sel_file.write_text(json.dumps(sel))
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
    sel_file.write_text(json.dumps(sel))
    return ids


class TooLarge(Exception):
    """The object is larger than the caller's limit; `size` is what the server announced (or what was read)."""

    def __init__(self, size: int):
        super().__init__(f"{size} bytes")
        self.size = size


_LOCAL = threading.local()       # per thread: {host: HTTPSConnection}, kept open between requests


def _get(url: str, timeout: float, max_bytes: int | None = None) -> bytes:
    """GET `url`. HTTPS requests reuse one connection per thread and host (a new TLS handshake per request
    cost about 0.13 s of each 0.2 s metadata request). With `max_bytes`, an object announced as larger is
    not downloaded: TooLarge is raised. Other schemes (file://, in tests) go through urllib."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https":
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read() if max_bytes is None else r.read(max_bytes + 1)
        if max_bytes is not None and len(data) > max_bytes:
            raise TooLarge(len(data))
        return data
    conns = _LOCAL.__dict__.setdefault("conns", {})
    target = u.path + (f"?{u.query}" if u.query else "")
    for attempt in (0, 1):
        c = conns.get(u.netloc)
        fresh = c is None
        if fresh:
            c = conns[u.netloc] = http.client.HTTPSConnection(u.netloc, timeout=timeout)
        try:
            if c.sock is not None:
                c.sock.settimeout(timeout)
            c.request("GET", target, headers={"User-Agent": UA})
            r = c.getresponse()
        except (http.client.HTTPException, OSError):
            c.close()
            conns.pop(u.netloc, None)
            if fresh or attempt:          # a kept-open connection the server has closed gets one new try
                raise
            continue
        try:
            if r.status != 200:
                r.read()
                raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
            size = int(r.getheader("Content-Length") or 0)
            if max_bytes is not None and size > max_bytes:
                raise TooLarge(size)
            return r.read()
        except urllib.error.HTTPError:
            raise                          # the body was read: the connection stays usable
        except BaseException:
            c.close()                      # unread or half-read body: this connection cannot be reused
            conns.pop(u.netloc, None)
            raise
    raise RuntimeError("unreachable")


def _get_retry(url: str, timeout: float, tries: int = 4, max_bytes: int | None = None) -> bytes:
    for i in range(tries):
        try:
            return _get(url, timeout, max_bytes)
        except TooLarge:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or i == tries - 1:
                raise
        except Exception:  # noqa: BLE001  network: back off and retry
            if i == tries - 1:
                raise
        time.sleep(2 * 4 ** i)
    raise RuntimeError("unreachable")


_skip_mirror = [0]        # per process: articles left to take from the bucket after a slow mirror read


def _metadata(pmcid_v: str, mirror: Path | None = None, adaptive: bool = False) -> dict:
    """The article's bucket record. With `mirror`, the mirrored copy is tried first; `adaptive` leaves the
    mirror alone for MIRROR_SKIP articles after a read slower than MIRROR_SLOW_S (a busy disk)."""
    if mirror is not None and adaptive and _skip_mirror[0] > 0:
        _skip_mirror[0] -= 1
    elif mirror is not None:
        pid = pmcid_v.split(".")[0]
        local = Path(mirror) / pid[:5] / pid[:7] / pmcid_v / f"{pmcid_v}.metadata.json"
        t0 = time.time()
        try:
            return json.loads(local.read_text())
        except (OSError, ValueError):
            pass
        finally:
            if adaptive and time.time() - t0 > MIRROR_SLOW_S:
                _skip_mirror[0] = MIRROR_SKIP
    return json.loads(_get_retry(f"{_bucket()}/metadata/{pmcid_v}.json", 60))


def _s3_to_https(s3: str) -> tuple[str, str | None]:
    path, _, query = s3.removeprefix("s3://pmc-oa-opendata/").partition("?")
    md5 = query.removeprefix("md5=") if query.startswith("md5=") else None
    return f"{_bucket()}/{path}", md5


def _bucket() -> str:
    return os.environ.get("RNGDETECT_PDF_BUCKET", BUCKET).rstrip("/")


def fetch(pmcid_v: str, folder: Path, mirror: Path | None = None, adaptive: bool = False) -> dict:
    """Download one article's PDF into `folder`. Returns a record with 'status' and, when fetched, 'path'.
    `mirror`, `adaptive`: where the article's record is read (see `_metadata`)."""
    rec: dict = {"pmcid": pmcid_v}
    t0 = time.time()
    try:
        meta = _metadata(pmcid_v, mirror, adaptive)
        if meta.get("is_historical_ocr"):
            rec["status"] = "skipped_ocr_scan"
        elif not meta.get("pdf_url"):
            rec["status"] = "no_pdf"
        else:
            url, md5 = _s3_to_https(meta["pdf_url"])
            rec.update(url=url, md5=md5)
            data = _get_retry(url, 300, max_bytes=MAX_PDF_BYTES)
            rec["bytes"] = len(data)
            if md5 and hashlib.md5(data).hexdigest() != md5:
                rec["status"] = "md5_mismatch"
            elif not data.startswith(b"%PDF"):
                rec["status"] = "not_a_pdf"
            else:
                p = folder / f"{pmcid_v}.pdf"
                p.write_bytes(data)
                rec["status"], rec["path"] = "fetched", str(p)
    except TooLarge as e:                       # not downloaded
        rec["bytes"] = e.size
        rec["status"] = f"skipped_over_{MAX_PDF_BYTES // 1_000_000}MB"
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
    name, ids, mirror, spool, timeout, *rest = task          # mirror: '' = metadata from the bucket
    fetch_threads = rest[0] if rest else FETCH_THREADS
    adaptive = bool(rest[1]) if len(rest) > 1 else False
    values_dir = rest[2] if len(rest) > 2 else ""     # '' = don't save the extracted sequences
    mirror = Path(mirror) if mirror else None
    t0 = time.time()
    folder = Path(spool) / name
    st: dict = {"shard": name, "articles": len(ids), "files": 0, "bytes": 0, "sequences": 0, "eligible": 0,
                "coarse": 0, "by_kind": {}, "errors": [], "fetch": {}, "per_article": []}
    seqs: list = []
    value_rows: list = []
    try:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        with ThreadPoolExecutor(fetch_threads) as ex:
            recs = list(ex.map(lambda i: fetch(i, folder, mirror, adaptive), ids))
        st["fetch_seconds"] = round(time.time() - t0, 2)
        for rec in recs:
            key = rec["status"].split(":")[0]
            st["fetch"][key] = st["fetch"].get(key, 0) + 1
            if rec["status"] == "fetched":
                r = parse_file((name, rec["pmcid"], rec["path"], config.SHEET_MAX_ROWS, timeout,
                                bool(values_dir)))
                if values_dir:
                    value_rows += value_store.rows_for(
                        {"pmcid": rec["pmcid"], "pdf_md5": rec.get("md5"), "url": rec.get("url")}, r.get("all", []))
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
        if values_dir and "error" not in st:
            value_store.write(Path(values_dir) / f"{name}.parquet", value_rows)
            st["values_saved"] = len(value_rows)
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
        unit_articles: int = UNIT_ARTICLES, metadata: str = "auto", fetch_threads: int = FETCH_THREADS,
        save_values: bool = True, log=print) -> dict:
    """`mirror` supplies the article list (its bucket inventory). `metadata` says where each article's
    record with its PDF link is read: 'auto' (the mirror, the bucket while the mirror disk is slow),
    'mirror' (always the mirror first) or 'bucket'. `save_values` writes every extracted sequence to
    <out>/values/<unit>.parquet (see value_store) for data-reuse scans."""
    if metadata not in ("auto", "bucket", "mirror"):
        raise ValueError(f"metadata must be 'auto', 'bucket' or 'mirror', not {metadata!r}")
    out_dir = Path(out_dir)
    ids = article_list(out_dir, mirror, fraction, pmcids)
    spool = Path(spool) / out_dir.resolve().name
    shutil.rmtree(spool, ignore_errors=True)            # left over from a killed run
    spool.mkdir(parents=True, exist_ok=True)
    units = []
    for i in range(0, len(ids), unit_articles):
        name = f"u{i // unit_articles:06d}"
        units.append((name, (name, ids[i:i + unit_articles], "" if metadata == "bucket" else str(mirror),
                             str(spool), timeout, fetch_threads, metadata == "auto",
                             str(out_dir.resolve() / VALUES) if save_values else "")))
    info = {"corpus": "pmc-oa-opendata PDFs (vector plot markers)", "source": "pmc pdfs",
            "mirror": str(mirror), "fraction": None if pmcids else fraction, "n_articles": len(ids),
            "unit_articles": unit_articles, "file_timeout": timeout, "metadata": metadata,
            "fetch_threads": fetch_threads, "save_values": save_values}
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
