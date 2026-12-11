# Corpus screens

Five commands screen a whole literature corpus through one resumable pipeline (CPU parse workers, GPU
matching, CPU verification). They are built for specific local corpora:

| command | screens | needs |
|---|---|---|
| `europepmc` | tables in article XML | a Europe PMC open-access JATS dump (`--corpus`) |
| `pmc-sheets` | supplementary spreadsheets | a local mirror of the PMC Open Access bucket (`--mirror`) |
| `pmc-pdfs` | vector plot markers and text tables in article PDFs | the mirror's bucket inventory for the article list (`--mirror`); PDFs are streamed from the public bucket |
| `arxiv-src` | TeX tables, plotted numbers and data files in arXiv source packages | Parquet shards of the Hugging Face dataset `secemp9/arxiv-complete`, `source` config (`--corpus`) |
| `fileset` | every data and table file under a folder of paper folders | nothing else |

The default corpus and mirror paths in the code are those of the machine the screens were run on, so
pass `--corpus` or `--mirror`. All five use a CUDA GPU unless `--cpu` is given (fingerprint matching
only, no coarse scan), and the GPU path needs the `gpu` extra (`torch`, `triton`). Without a usable
CUDA device they print a yellow warning and run as with `--cpu`. `arxiv-src`, the
sequences `pmc-pdfs` saves and the data-reuse scan need the `corpus` extra (`duckdb`, `pyarrow`).

## Europe PMC tables

`rngdetect europepmc` screens every table in a local Europe PMC JATS dump: gzipped shards of
`<article>` elements (`--corpus`). The dump of 2026-07-25 has 1,277 shards with 7.96M articles.
Nothing is downloaded.

```bash
rngdetect build-index --decoy                     # once: same stream types, random seeds nobody types
rngdetect europepmc --out runs/europepmc --jobs 8                 # all shards, resumable
rngdetect europepmc --out runs/europepmc_decoy --index ~/.cache/rngdetect/index_decoy --shard-list S
```

- **Tables** (`sources/jats_tables.py`) are read as XHTML (with `colspan`/`rowspan` expanded) or
  OASIS tables.
  - Every numeric column becomes a sequence, plus every row of a table with 8 or more columns.
  - The leading number of each cell is read: `12.3 ± 4.5`, `0.85 (0.80–0.90)`, `23 (45%)`,
    unicode minus and thousands separators are handled.
  - When most cells of a column also carry a second number, after `±` or `(`, that is its own
    sequence.
  - Censored values (`<0.001`) and ranges are not numbers.
  - Precision comes from the printed decimals.
  - The dump is double-encoded (UTF-8 read as Latin-1 and re-encoded), so a minus sign arrives
    as `âˆ'` and `±` as `Â±`. `fix_text` re-decodes each such run before parsing. Without that, negative
    numbers are lost.
- **Margin**: a corpus run accepts a match only 36 bits beyond its search size (`--margin-bits`),
  about 10 + log2(4·10⁷ sequences). That keeps the expected number of chance hits across the
  whole corpus below about 1/1000. Sequences that could not reach that bar even with a perfect
  match are dropped before matching.
- **Pipeline**: three stages, so the CPUs and the GPU stay busy at the same time.
  1. **CPU workers** (half the cores minus 2, nice 10, one math thread each) parse a shard.
     They prepare each column's fingerprint key ranges and, for coarse columns, its centred
     correlation query.
  2. **GPU, main process**:
     - Fingerprint lookup (`index/gpu_lookup.py`): every shard's sorted keys are resident
       (~6 GB). Range queries for thousands of columns run as one batched `searchsorted`,
       bounded to about 7 GB of working memory. The result equals `StreamIndex.query`.
     - The coarse correlation scan uses a fused Triton kernel (`match/gpu_fused.py`). It
       compares the leading 64 or fewer values of each coarse column (fewer than half its points
       usable by fingerprints) with every window of every stream, in fp16 with fp32 sums, and
       writes out only windows above a precision-based threshold. That takes about 0.8 ms per
       column on an RTX 5090, against 25 to 40 ms with the unfused batched products.
     - Columns with fewer than 3 distinct values left after clipping are skipped. Their
       normalised noise can exceed r = 1 and overflow the candidate buffer.
  3. **CPU workers** verify candidates in float64. When a column of an article matches, the
     other columns of that article get a known-seed scan.
  - Trend-plus-noise matching is not run on tables.
  - The full corpus takes about 2.6 h, at 800 articles/s.
- **Output** (under `--out`):
  - `run.json`: the run's settings, index and code version.
  - `tables/<shard>.jsonl`: hits, each with `context` giving the pmcid, table, column and rows.
  - `tables/<shard>.stats.json`: counts per shard. `verify_errors` counts sequences whose
    verification raised, and `verify_error_first` keeps the first such error.
  - `tables/<shard>.done`: marks a finished shard, so a rerun resumes.
  - `manifest/<shard>.jsonl`: supplement and PDF links per article, for the spreadsheet and PDF
    phases.
- **Failures that stop a run** (finished units are kept; run the same command again to resume):
  - A CUDA fault: the CLI exits with status 75, which the systemd units restart on
    (`RestartForceExitStatus=75`). A unit that faults the GPU twice is then screened
    without the coarse scan.
  - A worker process killed from outside (earlyoom, the OOM killer): the run stops with
    `WorkerLost` instead of waiting for a result that will never come.
- **Low memory does not stop a run.** Below 12 GB available no new unit is queued while others
  are in flight; below 8 GB the run waits, holding no unit, until memory is back.
  `scripts/mem_watchdog.sh` stops the units below 7 GB.
- A unit's stats also carry `coarse_dropped` (coarse columns given no correlation scan because
  far too many windows passed their threshold) and `coarse_scans_cut` when either happened.
- `--cpu` runs without the GPU: fingerprint matching only, no coarse scan. A run started without
  `--cpu` on a machine with no usable CUDA device falls back to this, with a warning (`run.json` then
  says `"gpu": false`). `--max-articles` and
  `--shards` are for quick tests.
- **Checks**:
  - `benchmark/plant_jats.py` appends synthetic articles with seeded table columns to a real
    shard. All 6 are recovered at the corpus margin (NumPy legacy normal and uniform, Python
    `random.gauss` as `mean ± SD` cells, `default_rng`, and a 12-value column), with no hits
    among the 300 real articles.
  - The decoy index measures the chance-hit rate on real shards.

## Supplementary spreadsheets, file sets, article PDFs and arXiv sources

Four more runners send other inputs through the same three-stage pipeline (`corpus/europepmc.py`
`run_units`), with the same resume, stop and restart behaviour:

- `rngdetect pmc-sheets --out RUN [--pmcids LIST]` screens the supplementary spreadsheets
  (xlsx, xlsm, xls, csv, tsv) of a PMC Open Access mirror (`--mirror`), which is only read.
  - One unit is a few articles of one four-digit shard folder; results are in
    `RUN/sheets/<unit>.jsonl|.stats.json|.done`.
  - Margin 36 bits. Each file is read in a forked child with a time limit (`--file-timeout`,
    120 s), so a parser crash or hang costs that file only; a workbook whose reader crashes is
    retried with calamine.
  - Caps, all counted in the unit's stats: 100,000 rows per sheet, 2,000 row sequences per file,
    40,000 sequences and 4 million values per unit, and the first 20,000 values of a column.
- `rngdetect fileset ROOT [ROOT ...] --out RUN` screens the data and table files of a folder of
  paper folders (an author set): spreadsheets and data files, tables in XML, HTML, Word and PDF
  text, and vector plot markers. One unit per file, in `RUN/files/`.
  - Margin 30 bits (10 + log2 of a million sequences). The same caps as `pmc-sheets`.
  - Ordered data only: raster plots and sorted values stay with `rngdetect screen`.
  - `scripts/set_prepare.py PROJECT WORK_DIR` inventories a set and extracts its archives into
    `WORK_DIR/archives/` (a second ROOT); `scripts/set_report.py` builds the per-paper report.
  - `--ext sav,docx` narrows the file types; `--min-bytes`/`--max-bytes` pick a size tier (run big
    files with fewer `--jobs`); `--cache-list` reuses the folder walk between tiers and restarts.
- `rngdetect pmc-pdfs --out RUN [--fraction F | --pmcids LIST]` streams article PDFs from the
  public `pmc-oa-opendata` bucket and screens their vector plot markers and text tables. One unit
  is 25 articles (`--unit-articles`), in `RUN/pdfs/`.
  - The article list is the latest version of each PMCID in the mirror's bucket inventory. A
    fraction is chosen by a hash of the PMCID, so a pilot is a fixed set that a larger run
    contains. The list and its selection are kept in `RUN/articles.txt` and `articles.json`; a
    run folder is not reused for a different selection.
  - Each PDF is MD5-checked, parsed in a forked child, and deleted after its unit, except the
    PDFs of articles with tier 1-2 hits, which are kept in `RUN/hit_pdfs/`.
  - `--fetch-threads` (default 8) sets the downloads at once per worker. `--metadata` says where
    each article's record with its PDF link is read: `auto` (default: the mirror's copy, the
    bucket while the mirror disk is slow), `mirror` or `bucket`.
  - Margin 36 bits. PDFs over 100 MB and historical OCR scans are skipped and counted.
  - Every extracted sequence, matched or not, is also written to `RUN/values/<unit>.parquet` for
    the data-reuse scan below (`--no-save-values` turns this off).
- `rngdetect arxiv-src --out RUN --corpus DIR [--shards LIST]` screens arXiv source packages
  (`corpus/arxiv_src.py`). One unit is one Parquet shard, in `RUN/src/`; `RUN/manifest/` holds one
  line per paper (counts, repository and data links, seeds stated in the TeX or set in code files).
  - TeX tables (`sources/tex_tables.py`), plotted numbers in pgfplots and TikZ sources
    (`sources/tex_plots.py`), and data files (csv, tsv, dat, txt, xlsx, xls, mat, npy).
  - Tables and data files also give row-major blocks of adjacent columns
    (`sources/interleave.py`), for matrices filled row by row.
  - Margin 37 bits. Caps per paper: 10,000 column sequences and 2,000 row sequences.
  - Figures in the packages (PDF, EPS, PNG) are not screened yet; see `arxiv_screen_plan.md`.

### Trend-plus-noise rerun of the spreadsheets (partial)

`run_units` runs only the ordered matcher and the coarse correlation scan, so none of the corpus
screens looked for trend plus noise (`match/trend.py`). `scripts/trend_sheets.py VALUES_DIR OUT_DIR
[--follow]` runs that pass on the GPU over the spreadsheet values saved by `runs/sheet_values_full.sh`:
sequences with n ≥ 20, shortlist seeds, about 2 ms per sequence.

Run of 2026-12-08/09, stopped by hand: values saved for 42,600 of 114,211 units; trend pass done on
20,823 units (81,004 articles, 23.6M sequences, about 18% of the spreadsheet articles). 879 hits in 30
papers, none a real trend (all constant + noise); 29 papers were already top-level findings, one is new
(PMC12369048). Status, outputs and resume commands: `/media/dan/24tb/rngdetect_runs/pmc_sheets_trend/STATUS.md`.

## Data reuse across papers

A side product of the PDF screen, with no generator matching: the same sequence of numbers appearing
in two papers. `corpus/value_store.py` saves each sequence with hash keys that are equal for copies
at any scale, offset or axis direction, for re-rounded copies, and for the same values in another
order. The scripts run in this order:

| script | step |
|---|---|
| `reuse_extract_sheets.py` | optional: save the values of supplementary spreadsheets in the same format |
| `reuse_scan.py` | find informative sequences shared by two or more papers (`pairs.csv`) |
| `reuse_classify.py` | label the innocent kinds: corrections, the same work twice, shared pages, front matter |
| `reuse_rank.py` | keep pairs with no shared author and rank them |
| `reuse_build.py` | build one paper folder per pair, with both papers and the shared values |
| `run_reuse_agents.py` | triage each folder with an agent (`prompts/reuse_triage_agent.md`) |
| `reuse_export.py` | export the triaged folders as findings (producer `reuse_track`) |

Each script's docstring gives its usage.
