"""Screen the supplementary spreadsheets (xlsx/xls/csv/tsv) of the shared PMC Open Access mirror.

The mirror (/media/dan/24tb/corpora/pmc_oa, written by the image-analysis tool's `pmc-oa-mirror`, phase
`sheets`) is read only. Its layout is PMC12/PMC1234/PMC12345678.1/<object names>; one work unit is one
four-digit shard folder (PMC12/PMC1234), or UNIT_ARTICLES articles of it (`<shard>_cNNN`) when the folder
holds more, so resume, stats and hits are per unit as in the table screen.

Matching is the table screen's pipeline (corpus/europepmc.py: GPU fingerprint lookup + fused correlation
scan, CPU verification, then the matched seed's streams in full for the article's other columns); only the
parse stage differs: each sheet goes through sources/tabular.extract (columns, and rows of wide sheets).

Layout of one run:
    <out>/run.json
    <out>/sheets/<PMC12_PMC1234>.jsonl        hits (rngdetect Hit + pmcid/file/sheet/cells context)
    <out>/sheets/<PMC12_PMC1234>.stats.json   articles, files, sequences, eligible, file errors, seconds
    <out>/sheets/<PMC12_PMC1234>.done
"""

from __future__ import annotations

import os
import signal
import sys
import time
import traceback
from pathlib import Path

# macOS only: numpy's Accelerate BLAS loads Swift, and the Objective-C runtime then kills a child of
# os.fork() (extract_isolated) that touches a class another thread was initialising ("objc ... fork()
# was called ... Crashing instead"), so files were lost as crashes. The runtime reads this variable at
# process start: setting it here reaches the run_units workers, which are started with spawn after this
# import and are the processes that fork. No effect on Linux.
if sys.platform == "darwin":
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

from .. import config
from ..sources.registry import column_pairs
from .europepmc import AXIS_ORDER, CORPUS_MARGIN, _W, prepare_sequence, run_units

DEFAULT_MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
SHEET_EXT = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv"}
MAX_BYTES = 50_000_000        # the mirror's own cap for the sheets phase
MAX_ROWS = config.SHEET_MAX_ROWS   # rows read per sheet
FILE_TIMEOUT = 120            # seconds per file before it is logged and skipped
UNIT_ARTICLES = 4          # articles per screening unit (bounds the runner's memory)
# A tall table gives one short "row" sequence per table row: a 100,000-row sheet produced 100k
# sequences, which with their fingerprints, GPU queries and candidates grew one worker past 16 GB and
# stalled the screen. A table generated row by row matches the stream from its first rows, so only
# the first ROW_SEQS_PER_FILE row sequences of each file are kept; UNIT_SEQS_MAX bounds the unit.
# What is skipped is counted in the unit's stats (rows_skipped, seqs_skipped_budget).
ROW_SEQS_PER_FILE = config.ROW_SEQS_PER_FILE
UNIT_SEQS_MAX = 40_000
# Values kept per unit, and per sequence. A unit's parsed sequences (values plus fingerprint keys,
# about 30 bytes per value) are pickled to the main process and on to a verify worker; units of
# tens of thousands of long columns made multi-GB transfers that pushed the run over its memory
# limit and stalled it (2026-11-12). A generated column matches from its first values, so a long
# column is cut to its first SEQ_MAX_VALUES. Both are counted in the unit's stats.
UNIT_VALUES_MAX = 4_000_000
SEQ_MAX_VALUES = 20_000


def extract_isolated(path: Path, max_rows: int, timeout: int, extract_fn=None):
    """tabular.extract in a forked child: a parser segfault or hang costs this file, not the worker.
    A workbook whose default reader crashes is retried once with calamine.
    Returns (sequences, None) or ([], 'timeout' | 'crash: signal N' | 'ExcType: message').
    `extract_fn(path, max_rows, engine)` replaces tabular.extract (corpus/fileset.py reads other file types)."""
    seqs, err = _extract_child(path, max_rows, timeout, None, extract_fn)
    if err is not None and err.startswith("crash") and Path(path).suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        seqs2, err2 = _extract_child(path, max_rows, timeout, "calamine", extract_fn)
        if err2 is None:
            return seqs2, None
    return seqs, err


CHILD_EXTRA_GB = float(os.environ.get("RNGDETECT_CHILD_MEM_GB", "3"))   # per-file parse memory above the fork's


def _limit_child_memory() -> None:
    """Cap one file's parse at CHILD_EXTRA_GB of new heap (RLIMIT_DATA, which counts private anonymous
    memory on Linux >= 4.7): a pathological file then fails alone with MemoryError ('file_error') instead of
    pushing its run past the unit's MemoryMax, where the kernel kills the whole run (seen 2026-11-17: one
    PDF's parse grew to 7 GB)."""
    if CHILD_EXTRA_GB <= 0:
        return
    try:
        import resource
        with open("/proc/self/status") as f:
            vm_data = next(int(l.split()[1]) * 1024 for l in f if l.startswith("VmData:"))
        lim = vm_data + int(CHILD_EXTRA_GB * 2**30)
        resource.setrlimit(resource.RLIMIT_DATA, (lim, lim))
    except Exception:  # noqa: BLE001  never let the guard itself stop a parse
        pass


def _extract_child(path: Path, max_rows: int, timeout: int, engine: str | None, extract_fn=None):
    import pickle
    import select
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                       # child
        os.close(r)
        # A parser crash must end this child at once. Handlers inherited from the parent (faulthandler,
        # native libraries) can block on a lock some other thread held at the fork, and the crash would
        # then be reported as a timeout, without the calamine retry.
        try:
            import faulthandler
            faulthandler.disable()
            for sig in (signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT):
                signal.signal(sig, signal.SIG_DFL)
        except Exception:  # noqa: BLE001
            pass
        _limit_child_memory()
        try:
            if extract_fn is not None:
                payload = ("ok", extract_fn(path, max_rows, engine))
            else:
                from ..sources import tabular
                payload = ("ok", tabular.extract(path, max_rows=max_rows, raise_errors=True, engine=engine,
                                                 column_pairs=column_pairs()))
        except BaseException as e:  # noqa: BLE001
            payload = ("err", f"{type(e).__name__}: {e}"[:300])
        try:
            data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            with os.fdopen(w, "wb") as f:
                f.write(data)
        finally:
            os._exit(0)
    os.close(w)
    chunks, deadline, timed_out = [], time.time() + timeout, False
    with os.fdopen(r, "rb", buffering=0) as f:
        while True:
            left = deadline - time.time()
            if left <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([f], [], [], min(left, 5.0))
            if not ready:
                continue
            b = f.read(1 << 20)
            if not b:
                break
            chunks.append(b)
    if timed_out:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        return [], "timeout"
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        return [], f"crash: signal {os.WTERMSIG(status)}"
    try:
        kind, val = pickle.loads(b"".join(chunks))
    except Exception as e:  # noqa: BLE001
        return [], f"crash: unreadable result ({type(e).__name__})"
    return (val, None) if kind == "ok" else ([], val)


def sheet_files(article_dir: Path, exts: set[str] | None = None) -> list[Path]:
    """Spreadsheets of one mirrored article; in-progress `.part-*` downloads and metadata are skipped.
    `exts` narrows the file types (e.g. {".xls"} to re-screen one format)."""
    out = []
    for f in sorted(article_dir.iterdir()):
        if f.name.startswith(".") or ".part-" in f.name or not f.is_file():
            continue
        if f.suffix.lower() in (exts or SHEET_EXT):
            out.append(f)
    return out


def unit_name(shard_dir: Path) -> str:
    return f"{shard_dir.parent.name}_{shard_dir.name}"


def list_units(mirror: Path, pmcids: set[str] | None = None) -> list[tuple[Path, list[Path]]]:
    """(shard folder, article folders to screen) for every shard that holds at least one wanted article.
    `pmcids` (with or without version) restricts the screen to a pilot or targeted list."""
    if pmcids:                                  # look the listed articles up by path, no shard listing
        shards: dict[Path, list[Path]] = {}
        for p in sorted(set(pmcids)):
            pid = p.split(".")[0]
            num = pid[3:]
            sd = mirror / f"PMC{num[:2]}" / f"PMC{num[:4]}"
            if "." in p:
                arts = [sd / p] if (sd / p).is_dir() else []
            else:
                # the latest version, by number (as text, ".10" would sort before ".9")
                arts = sorted((a for a in sd.glob(f"{pid}.*") if a.is_dir()),
                              key=lambda a: (int(v) if (v := a.name.rsplit(".", 1)[-1]).isdigit() else -1, a.name))[-1:]
            if arts:
                shards.setdefault(sd, []).extend(arts)
        return [(sd, sorted(set(a))) for sd, a in sorted(shards.items())]
    out = []
    for top in sorted(mirror.glob("PMC[0-9]*")):
        for sd in sorted(top.glob("PMC[0-9]*")):
            arts = [a for a in sorted(sd.iterdir()) if a.is_dir() and a.name.startswith("PMC")]
            if arts:
                out.append((sd, arts))
    return out


def parse_sheet_shard(task: tuple) -> dict:
    """Sequences of one mirror shard's spreadsheets worth matching, with their GPU query preparations."""
    name, article_dirs, max_rows, timeout, *rest = task
    exts = set(rest[0]) if rest and rest[0] else None
    index = _W["index"]
    t0 = time.time()
    st = {"shard": name, "articles": 0, "with_sheets": 0, "files": 0, "bytes": 0, "sequences": 0,
          "eligible": 0, "coarse": 0, "file_errors": 0, "file_timeouts": 0, "file_crashes": 0, "files_over_cap": 0,
          "by_ext": {}, "len_hist": {}, "eligible_len_hist": {}, "errors": []}
    seqs: list[tuple] = []
    n_values = 0
    try:
        for k, ad in enumerate(article_dirs):
            ad = Path(ad)
            st["articles"] += 1
            files = sheet_files(ad, exts)
            st["with_sheets"] += bool(files)
            pmcid_ver = ad.name
            for f in files:
                size = f.stat().st_size
                if size > MAX_BYTES:
                    st["files_over_cap"] += 1
                    continue
                st["files"] += 1
                st["bytes"] += size
                ext = f.suffix.lower()
                st["by_ext"][ext] = st["by_ext"].get(ext, 0) + 1
                found, err = extract_isolated(f, max_rows, timeout)
                if err is not None:
                    key = "file_timeouts" if err == "timeout" else ("file_crashes" if err.startswith("crash") else "file_errors")
                    st[key] = st.get(key, 0) + 1
                    st["errors"].append(f"{pmcid_ver}/{f.name}: {err}"[:300])
                    continue
                n_rows = 0
                for s in sorted(found, key=lambda q: AXIS_ORDER.get(q.provenance.axis, 0)):   # columns first
                    st["sequences"] += 1
                    if s.provenance.axis == "row":
                        n_rows += 1
                        if n_rows > ROW_SEQS_PER_FILE:
                            st["rows_skipped"] = st.get("rows_skipped", 0) + 1
                            continue
                    if len(seqs) >= UNIT_SEQS_MAX:
                        st["seqs_skipped_budget"] = st.get("seqs_skipped_budget", 0) + 1
                        continue
                    if len(s.values) > SEQ_MAX_VALUES:
                        s.values = s.values[:SEQ_MAX_VALUES]
                        st["seqs_truncated"] = st.get("seqs_truncated", 0) + 1
                    if n_values + len(s.values) > UNIT_VALUES_MAX:
                        st["values_skipped_budget"] = st.get("values_skipped_budget", 0) + len(s.values)
                        continue
                    b = str(min(len(s) // 10 * 10, 100))
                    st["len_hist"][b] = st["len_hist"].get(b, 0) + 1
                    prep = prepare_sequence(s.values, s.precision, index, s.provenance.axis)
                    if prep is None:
                        continue
                    st["eligible"] += 1
                    st["eligible_len_hist"][b] = st["eligible_len_hist"].get(b, 0) + 1
                    st["coarse"] += prep[2]
                    prov = s.provenance.to_dict()
                    ex = dict(prov.get("extra") or {})
                    ex.update({"pmcid": pmcid_ver.split(".")[0], "pmcid_ver": pmcid_ver, "file": f.name,
                               "sheet": (prov.get("locator") or "").removeprefix("sheet ") or None})
                    prov["extra"] = ex
                    n_values += len(s.values)
                    seqs.append((k, s.values, s.precision, prov, prep[0], prep[1]))
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    st["errors"] = st["errors"][:50]
    st["parse_seconds"] = round(time.time() - t0, 2)
    return {"shard": name, "stats": st, "seqs": seqs}


def run(out_dir: Path, mirror: Path = DEFAULT_MIRROR, pmcids: set[str] | None = None,
        jobs: int | None = None, index_dir: Path | None = None, margin: float = CORPUS_MARGIN,
        gpu: bool = True, nice: int = 10, max_rows: int = MAX_ROWS, timeout: int = FILE_TIMEOUT,
        exts: set[str] | None = None, log=print) -> dict:
    ext_list = sorted(exts) if exts else None
    units = []
    for sd, arts in list_units(Path(mirror), pmcids):
        # A mirror shard can hold hundreds of wanted articles; the runner keeps several parsed units in
        # memory at once, so big shards are split into chunks (names unchanged for small shards, so
        # earlier runs still resume).
        arts = [str(a) for a in arts]
        chunks = [arts] if len(arts) <= UNIT_ARTICLES else \
            [arts[i:i + UNIT_ARTICLES] for i in range(0, len(arts), UNIT_ARTICLES)]
        for i, ch in enumerate(chunks):
            name = unit_name(sd) if len(chunks) == 1 else f"{unit_name(sd)}_c{i:03d}"
            units.append((name, (name, ch, max_rows, timeout, ext_list)))
    units.sort(key=lambda u: -len(u[1][1]))          # most articles first: shorter tail
    info = {"corpus": str(mirror), "source": "pmc_oa sheets", "n_pmcids": len(pmcids) if pmcids else None,
            "max_rows": max_rows, "file_timeout": timeout, "exts": ext_list,
            "column_pairs": column_pairs()}
    return run_units(Path(out_dir), units, parse_sheet_shard, "sheets", info, jobs=jobs, index_dir=index_dir,
                     margin=margin, gpu=gpu, nice=nice, log=log)
