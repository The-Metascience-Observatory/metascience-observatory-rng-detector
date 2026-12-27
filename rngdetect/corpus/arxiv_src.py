"""Stage A of the arXiv screen: TeX tables, plotted numbers in the TeX, and data files of the arXiv
source packages (docs/arxiv_screen_plan.md).

Corpus: the Hugging Face `secemp9/arxiv-complete` `source` config, 1,586 Parquet shards on
/media/dan/24tb/corpora/arxiv_hf/source/ (read only), one row per file of a paper's latest source
package: paper_id, path, size, sha256, content. A paper's rows are contiguous. The shards are read with
DuckDB (the pyarrow 19 of this environment cannot read them), fetching only the rows whose file type
this stage reads, so a shard costs a few seconds and under 1 GB.

One work unit is one shard. Per paper:
- every `.tex`/`.ltx`/`.tikz`/`.pgf` file: tables (sources/tex_tables.py) and plotted numbers
  (sources/tex_plots.py);
- data files (`.csv .tsv .dat .txt .xlsx .xls .mat .npy`): written to a private temp file and read by
  sources/tabular.py in a forked child with a time and memory cap (pmc_sheets.extract_isolated);
- tables and data files also give row-major blocks of adjacent columns (sources/interleave.py), for
  matrices NumPy filled row by row;
- a manifest line: counts, the repository and data-deposit links in the TeX, the seeds it states or that
  code files in the package set, and the data files plots read.

Matching is the shared corpus pipeline (europepmc.run_units: GPU fingerprint lookup and coarse scan,
CPU verification). Output:
    <out>/run.json
    <out>/src/<shard>.jsonl | .stats.json | .done
    <out>/manifest/<shard>.jsonl          one line per paper with TeX, data or links
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from .. import config
from .europepmc import AXIS_ORDER, _W, prepare_sequence, run_units
from .pmc_sheets import FILE_TIMEOUT, SEQ_MAX_VALUES, extract_isolated

DEFAULT_CORPUS = Path("/media/dan/24tb/corpora/arxiv_hf/source")
MARGIN = 37.0                 # ~10 + log2(sequences) + 1: about 5e7 expected in stage A (shard train-01200: 44.8k eligible)
TEX_EXT = (".tex", ".ltx", ".tikz", ".pgf")
DATA_EXT = (".csv", ".tsv", ".dat", ".txt", ".xlsx", ".xls", ".mat", ".npy")
CODE_EXT = (".py", ".m", ".r", ".jl", ".ipynb", ".c", ".cpp", ".cc", ".f90", ".f")   # seed harvest only
MAX_TEX_BYTES = 20_000_000
MAX_DATA_BYTES = 50_000_000
MAX_CODE_BYTES = 5_000_000
# Eligible sequences kept per paper, so one paper of huge data files cannot fill a unit. Columns (and
# pgfplots lists and row-major blocks) are queued before rows, and rows have their own, smaller cap: in the
# pilot a single cap of 3,000 dropped ~46k sequences, nearly all rows of wide .dat/.xlsx sweeps, and the
# data columns queued behind them.
PAPER_COLS_MAX = 10_000
PAPER_ROWS_MAX = 2_000
PAPER_PAIRS_MAX = 2_000       # column pairs (sources/column_pairs.py), after the paper's own columns and rows
UNIT_VALUES_MAX = 6_000_000   # values kept per unit (pickled to the main process and a verify worker)

_LINK = re.compile(
    r"https?://(?:www\.)?(github\.com|gitlab\.com|bitbucket\.org|zenodo\.org|doi\.org/10\.5281/zenodo|"
    r"figshare\.com|osf\.io|datadryad\.org|dataverse\.[a-z.]+|[a-z.]*dataverse\.[a-z.]+|kaggle\.com|"
    r"huggingface\.co|codeocean\.com|data\.mendeley\.com)(/[^\s{}\\\"'<>,;)\]]*)?", re.I)
_SEED_TEXT = re.compile(r"(?i)\b(?:random\s+)?seeds?\b(?:\s+(?:value|number|of|was|is|were|are|set\s+to|=|:|equal\s+to)){0,3}"
                        r"\s*\$?\s*(\d{1,10})\b")
_SEED_CODE = re.compile(
    r"(np\.random\.seed|numpy\.random\.seed|random\.seed|default_rng|RandomState|set\.seed|torch\.manual_seed|"
    r"torch\.cuda\.manual_seed(?:_all)?|tf\.random\.set_seed|tf\.set_random_seed|jax\.random\.PRNGKey|"
    r"Random\.seed!|MersenneTwister|Xoshiro|rng|srand|seed_everything|random_state|seed)\s*[=(]\s*(\d{1,12})\b")


def list_shards(corpus: Path = DEFAULT_CORPUS, only: list[str] | None = None) -> list[Path]:
    shards = sorted(Path(corpus).glob("train-*-of-*.parquet"))
    if only:
        want = set()
        for o in only:
            o = o.strip()
            want.add(f"train-{int(o):05d}" if o.isdigit() else o.replace(".parquet", "").split("-of-")[0])
        shards = [s for s in shards if shard_name(s) in want]
    return shards


def shard_name(path) -> str:
    return Path(path).name.split("-of-")[0]          # train-01000


def read_shard(path: Path, exts: tuple[str, ...], max_bytes: int) -> list[tuple[str, list[tuple]]]:
    """[(paper_id, [(path, size, sha256, content)])] for the rows of the wanted file types, papers in
    shard order. The connection is closed before returning (workers fork children afterwards)."""
    import duckdb
    pat = r"\.(" + "|".join(e.lstrip(".") for e in exts) + r")$"
    con = duckdb.connect(config={"threads": 1, "memory_limit": "1GB"})
    try:
        con.execute("SET enable_progress_bar = false")
        cur = con.execute("SELECT paper_id, path, size, sha256, content FROM read_parquet(?) "
                          "WHERE regexp_matches(lower(path), ?) AND size <= ?", [str(path), pat, max_bytes])
        papers: list[tuple[str, list[tuple]]] = []
        while True:
            rows = cur.fetchmany(1000)
            if not rows:
                break
            for pid, p, size, sha, content in rows:
                if not papers or papers[-1][0] != pid:
                    papers.append((pid, []))
                papers[-1][1].append((p, size, sha, content))
    finally:
        con.close()
    return papers


def _decode(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("latin-1")


def harvest(texts: list[str], code: list[str]) -> tuple[list[str], list[dict]]:
    """(links, seeds) stated in a paper's TeX and code files."""
    links: dict[str, None] = {}
    seeds: list[dict] = []
    for t in texts:
        for m in _LINK.finditer(t):
            links[m.group(0).rstrip(".").rstrip("}")] = None
        for m in _SEED_TEXT.finditer(t):
            seeds.append({"seed": int(m.group(1)), "where": "tex",
                          "text": " ".join(t[max(0, m.start() - 60):m.end() + 20].split())[:160]})
    for c in code:
        for m in _SEED_CODE.finditer(c):
            seeds.append({"seed": int(m.group(2)), "where": "code", "call": m.group(1)})
    uniq, seen = [], set()
    for s in seeds:
        k = (s["seed"], s["where"], s.get("call"))
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    return list(links)[:200], uniq[:200]


def _extract_data(path, max_rows, engine):
    """Sequences of one data file (runs in the forked child of extract_isolated)."""
    from ..sources import registry, tabular
    p = Path(path)
    if p.suffix == ".npy":
        a = np.load(p, allow_pickle=False)
        if a.dtype.kind not in "fiu" or a.ndim not in (1, 2):
            return []
        a = a.reshape(-1, 1) if a.ndim == 1 else a
        csv = p.with_suffix(".csv")
        np.savetxt(csv, a[:max_rows], delimiter=",", fmt="%r" if a.dtype.kind == "f" else "%d")
        p = csv
    return tabular.extract(p, max_rows=max_rows, raise_errors=True, engine=engine,
                           max_row_seqs=config.ROW_SEQS_PER_FILE, row_major=True,
                           column_pairs=registry.column_pairs())


def parse_arxiv_shard(task: tuple) -> dict:
    """Sequences of one shard worth matching, with their GPU query preparations (a CPU worker)."""
    path, out_dir, max_papers, timeout = task
    index = _W["index"]
    name = shard_name(path)
    t0 = time.time()
    st = {"shard": name, "articles": 0, "with_tex": 0, "tex_files": 0, "tables": 0, "with_tables": 0,
          "plot_lists": 0, "with_plots": 0, "data_files": 0, "with_data": 0, "with_links": 0, "with_seeds": 0,
          "sequences": 0, "eligible": 0, "coarse": 0, "by_kind": {}, "by_axis": {}, "eligible_by_kind": {},
          "file_errors": 0, "errors": [], "read_seconds": 0.0}
    seqs: list[tuple] = []
    man: list[dict] = []
    n_values = 0
    tmp = Path(tempfile.mkdtemp(prefix="arxiv_src_"))
    try:
        papers = read_shard(Path(path), TEX_EXT + DATA_EXT + CODE_EXT, max(MAX_TEX_BYTES, MAX_DATA_BYTES))
        st["read_seconds"] = round(time.time() - t0, 2)
        for k, (pid, files) in enumerate(papers):
            if max_papers and k >= max_papers:
                break
            st["articles"] += 1
            found: list = []           # (Sequence, file label)
            texts, code = [], []
            rec = {"arxiv_id": pid, "tex_files": 0, "tables": 0, "plot_lists": 0, "data_files": 0,
                   "table_files": []}
            for fpath, size, sha, content in files:
                if content is None:
                    continue
                low = fpath.lower()
                label = f"{pid}/{fpath}"
                base = {"arxiv_id": pid, "paper": pid, "file": fpath, "sha256": sha}
                if low.endswith(TEX_EXT) and size <= MAX_TEX_BYTES:
                    from ..sources import tex_plots, tex_tables
                    text = _decode(content)
                    texts.append(text)
                    rec["tex_files"] += 1
                    try:
                        s1, n_tab = tex_tables.extract_text(text, label, base)
                        s2, info = tex_plots.extract_text(text, label, base)
                    except Exception as e:  # noqa: BLE001  one odd file must not lose the paper
                        st["file_errors"] += 1
                        st["errors"].append(f"{label}: {type(e).__name__}: {e}"[:300])
                        continue
                    rec["tables"] += n_tab
                    rec["plot_lists"] += info["coordinate_lists"] + info["inline_tables"] + \
                        (info["gnuplot_marks"] > 0) + (info["tikz_markers"] > 0)
                    rec["table_files"] += info["table_files"]
                    found += s1 + s2
                elif low.endswith(DATA_EXT) and size <= MAX_DATA_BYTES:
                    rec["data_files"] += 1
                    suf = ".txt" if low.endswith(".dat") else Path(low).suffix
                    f = tmp / f"d{rec['data_files']}{suf}"
                    f.write_bytes(content)
                    got, err = extract_isolated(f, config.SHEET_MAX_ROWS, timeout, extract_fn=_extract_data)
                    for q in tmp.iterdir():
                        q.unlink()
                    if err is not None:
                        st["file_errors"] += 1
                        st["errors"].append(f"{label}: {err}"[:300])
                        continue
                    for s in got:
                        s.provenance.file = label
                        s.provenance.extra = {**(s.provenance.extra or {}), **base}
                    found += got
                elif low.endswith(CODE_EXT) and size <= MAX_CODE_BYTES:
                    code.append(_decode(content))
            links, seeds = harvest(texts, code)
            rec.update({"links": links, "seeds": seeds})
            st["with_tex"] += rec["tex_files"] > 0
            st["tex_files"] += rec["tex_files"]
            st["tables"] += rec["tables"]
            st["with_tables"] += rec["tables"] > 0
            st["plot_lists"] += rec["plot_lists"]
            st["with_plots"] += rec["plot_lists"] > 0
            st["data_files"] += rec["data_files"]
            st["with_data"] += rec["data_files"] > 0
            st["with_links"] += bool(links)
            st["with_seeds"] += bool(seeds)
            n_kept = {"col": 0, "row": 0, "pair": 0}
            caps = {"col": PAPER_COLS_MAX, "row": PAPER_ROWS_MAX, "pair": PAPER_PAIRS_MAX}
            # columns first (TeX tables and plots, then data files), rows last: the caps below cut rows
            found.sort(key=lambda q: (AXIS_ORDER.get(q.provenance.axis, 0), q.provenance.source_kind == "tabular"))
            for s in found:
                st["sequences"] += 1
                kind = s.provenance.source_kind
                st["by_kind"][kind] = st["by_kind"].get(kind, 0) + 1
                ax = s.provenance.axis
                st["by_axis"][ax] = st["by_axis"].get(ax, 0) + 1
                if len(s.values) > SEQ_MAX_VALUES:
                    s.values = s.values[:SEQ_MAX_VALUES]
                    st["seqs_truncated"] = st.get("seqs_truncated", 0) + 1
                prep = prepare_sequence(s.values, s.precision, index, s.provenance.axis)
                if prep is None:
                    continue
                part = {"row": "row", "column-pair": "pair"}.get(s.provenance.axis, "col")
                if n_kept[part] >= caps[part]:
                    key = f"{part}s_skipped_paper_cap"
                    st[key] = st.get(key, 0) + 1
                    continue
                if n_values + len(s.values) > UNIT_VALUES_MAX:
                    st["values_skipped_budget"] = st.get("values_skipped_budget", 0) + len(s.values)
                    continue
                n_kept[part] += 1
                st["eligible"] += 1
                st["eligible_by_kind"][kind] = st["eligible_by_kind"].get(kind, 0) + 1
                st["coarse"] += prep[2]
                n_values += len(s.values)
                prov = s.provenance.to_dict()
                ex = dict(prov.get("extra") or {})
                ex.setdefault("pmcid", pid)          # the shared report code keys papers by `pmcid`
                if prov.get("source_kind") == "tabular":
                    ex["sheet"] = (prov.get("locator") or "").removeprefix("sheet ") or None
                prov["extra"] = ex
                seqs.append((k, s.values, s.precision, prov, prep[0], prep[1]))
            if rec["tex_files"] or rec["data_files"] or links or seeds:
                man.append(rec)
        mdir = Path(out_dir) / "manifest"
        mdir.mkdir(parents=True, exist_ok=True)
        with open(mdir / f"{name}.jsonl.tmp", "w") as f:
            for m in man:
                f.write(json.dumps(m) + "\n")
        os.replace(mdir / f"{name}.jsonl.tmp", mdir / f"{name}.jsonl")
    except Exception as e:  # noqa: BLE001
        st["error"] = f"{type(e).__name__}: {e}"
        st["traceback"] = traceback.format_exc()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    st["errors"] = st["errors"][:50]
    st["parse_seconds"] = round(time.time() - t0, 2)
    return {"shard": name, "stats": st, "seqs": seqs}


def run(out_dir: Path, corpus: Path = DEFAULT_CORPUS, shards: list[str] | None = None,
        jobs: int | None = None, index_dir: Path | None = None, margin: float = MARGIN, gpu: bool = True,
        nice: int = 10, max_papers: int = 0, timeout: int = FILE_TIMEOUT, log=print) -> dict:
    from ..sources.registry import column_pairs
    paths = list_shards(Path(corpus), shards)
    units = [(shard_name(p), (str(p), str(out_dir), max_papers, timeout)) for p in paths]
    info = {"corpus": str(corpus), "source": "arxiv source (HF secemp9/arxiv-complete)", "stage": "A",
            "max_papers": max_papers, "file_timeout": timeout, "column_pairs": column_pairs()}
    return run_units(Path(out_dir), units, parse_arxiv_shard, "src", info, jobs=jobs, index_dir=index_dir,
                     margin=margin, gpu=gpu, nice=nice, log=log)
