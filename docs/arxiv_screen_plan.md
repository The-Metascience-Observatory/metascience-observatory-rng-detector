# arXiv RNG screen: plan (draft, 2026-12-02)

Goal: find tables, figures and data files in arXiv papers whose values are draws from a known random
number generator, and separate the ones a paper presents as measured data from the many that are
openly simulated.

Status (2026-12-02): Stage A is built (`rngdetect arxiv-src`, corpus/arxiv_src.py, sources/tex_tables.py,
sources/tex_plots.py) and its 1% pilot has run. Stages B and C are not built.

### Stage A pilot (2026-12-02)
`runs/arxiv_src_pilot.sh`, out `/media/dan/24tb/rngdetect_runs/arxiv_src_pilot`, the 16 census shards,
4 workers, margin 36 bits, existing index.
- 29,869 papers with TeX or data files (the other ~2,850 of the 32,718 are PDF-only) in 19.5 minutes
  (26 papers/s). Reading is 92% of the time: DuckDB has to read whole row groups, figures included, so
  the shards are read at ~82 MB/s. The full corpus at this rate: about 34 hours.
- 136,468 tables in 18,568 papers; 15,156 plot lists in 449 papers; 5,191 data files in 864 papers;
  links in 3,724 papers; seeds stated in 101. 335,859 sequences, 222,303 worth matching (so about 22M
  for the corpus: 36 bits is about 10 + log2(N) + 2).
- 16 hits in 4 papers:
  - 1611.06740 (variational Fourier features for GPs): toy data, x = `np.random.seed(0)` uniform,
    caption says the data are drawn from a kernel. Disclosed, 12 hits (the same points in 12 subplots).
  - 2008.02386 (multi-fidelity GPs): a 10-entry projection vector = 0.298 x seed-1234 normal draws;
    the text says it is generated randomly with a fixed seed. Disclosed.
  - 2502.19898 (DML in Python): `data_continuous.csv`, column D = seed-42 normal draws; the paper says
    the data are simulated. Disclosed.
  - **1902.10585 (FastCal, robot self-calibration): possible lead.** Both runtime curves of the
    "Timing comparison" figure (`timing.tikz`, matlab2tikz, "runtime (ms)" over 0-20 s) are exactly
    1.5 + 0.15 x randn and 21 + 0.470 x randn from MATLAB `rng(0)`, draws 2010-2210 and 2211-2411 of
    the same stream (2,200 bits each). The text presents them as a comparison of implementations and
    says nothing about simulation. Needs a human look (other versions, journal version) before anything
    else.
- Gaps found, and fixed the same day:
  - `PAPER_SEQS_MAX` (3,000 per paper) dropped ~46k eligible sequences, mostly rows of big data files,
    and the data columns queued behind them. Now columns are queued first and capped at 10,000 per paper,
    rows at 2,000 (`PAPER_COLS_MAX`, `PAPER_ROWS_MAX`).
  - 4 `.mat` files failed in `tabular._read_mat`: `scipy.io.whosmat` raises TypeError on files holding
    MATLAB objects. It now falls back to `loadmat` and skips the object variables.
  - Columns of a matrix NumPy filled row by row (`normal(size=(1000, 3))`, X1-X3 of 2502.19898) are every
    k-th draw. Tables and data files now also give row-major blocks of 2-8 adjacent columns
    (sources/interleave.py, axis `row-major`).
  - Re-screen of shard 1200 with the fixes: sequences worth matching 17,449 -> 44,835 (30,626 of the
    72,317 sequences are row-major blocks), GPU 5 -> 25 s and verify 6 -> 36 s per shard, still well under
    the ~100 s read. X1-X3 of 2502.19898 now match (seed 42, draws 0-1499); no new papers. With ~2.5x
    the sequences, the corpus total is nearer 5e7, so 37 bits is the safer margin for the full run.

## 1. What is different from the PMC screens

- **Simulation is normal on arXiv.** About 10–12% of papers mention Monte Carlo in every year sampled.
  Synthetic data, toy examples and seeded benchmark runs are common in physics, statistics and ML.
  An RNG match there is expected, not a finding. A lead is a match in data the paper presents as
  **measured** (an experiment, an observation, a survey, a clinical or field sample). Triage (§6) has to
  make that call for every hit, and the per-paper text is available in the TeX to do it.
- **We have the authors' original files, not only the typeset paper.** Tables come as TeX with the
  printed digits; figures come as the PDF, EPS or PNG the author made, before the journal or arXiv
  touched them; and some papers ship the data file a plot was drawn from.
- **Other generators.** arXiv authors mostly use NumPy, PyTorch, C/C++, Julia, Fortran, Mathematica and
  ROOT, and much less R, SPSS, Stata or Excel (§5).
- **Terms.** arXiv allows research use and local copies but not re-serving the files. Findings pages may
  quote values and link the arXiv abstract; they should not host the source files.

## 2. What the corpus holds

Measured on 16 shards spread evenly over the 1,586 (32,718 papers, 490k files, 96 GB), then scaled by
about 99 to the 3.15M papers of the snapshot (2026-09-05). The local copy is
`/media/dan/24tb/corpora/arxiv_hf/source/`, one row per file of a paper's source package
(`paper_id, path, size, sha256, content`), latest version only.

| Content | Files (est.) | Size (est.) | Papers with it |
|---|---|---|---|
| `.tex` | 7.3M | 0.24 TB | 91% |
| Figure `.pdf` (and the full paper for PDF-only submissions) | 14.1M | 3.6 TB | 43% |
| `.eps` / `.ps` | 7.8M | 1.7 TB | 25% / 4% |
| `.png` / `.jpg` | 10.9M | 3.0 TB | 21% / 6% |
| `.svg` | 72k | 32 GB | 0.5% |
| Data: `.csv`, `.dat`, `.txt`, `.xlsx`, `.mat` | ~0.5M | ~16 GB | 0.2–2% each |
| `.json` (mostly tool metadata, 12% of papers; numeric ones to be checked) | 0.4M | small | 12% |
| Code: `.py`, `.m` | ~60k | small | 0.1–0.2% |

TeX features, share of papers in four sampled shards (2007 / 2019 / 2024 / 2026):

| Feature | 2007 | 2019 | 2024 | 2026 |
|---|---|---|---|---|
| `tabular` table | 28% | 46% | 60% | 68% |
| pgfplots axis | 0% | 1.4% | 2.0% | 3.1% |
| `\addplot coordinates` / `\addplot table` (plotted numbers in the source) | 0% | 1.4% | 2.0% | 4.0% |
| TikZ picture | 0.1% | 9.3% | 9.5% | 15% |
| GitHub link | 0% | 9.3% | 23% | 25% |
| Zenodo link | 0% | 0.3% | 0.9% | 2.4% |
| figshare / OSF / Dryad / Dataverse link | 0% | 0.1% | 0.2% | 0.7% |
| "random seed" or `seed = N` | 0.2% | 1.1% | 3.4% | 13% |

Scaled up, that is roughly 1.5M papers with tables, 40–60k with plotted numbers in the TeX, and
400–500k distinct GitHub links.

## 3. Stages, cheapest and strongest first

### Stage A: TeX tables, plotted numbers and data files (CPU only)
The best evidence, like the JATS tables: the exact printed digits.
- **TeX tables** (new `sources/tex_tables.py`): `tabular`, `tabular*`, `tabularx`, `longtable`,
  `array`, after resolving `\input`/`\include` inside the package and expanding simple
  `\newcommand`s. Handle `\multicolumn`/`\multirow`, `$...$`, `\pm` (value and error as separate
  columns), siunitx `S` columns and `\num{}`, `\textbf`, footnote marks. Columns and rows go through the
  existing `prepare_sequence` with the precision taken from the printed digits.
- **Plotted numbers in the TeX** (new `sources/tex_plots.py`): pgfplots `\addplot coordinates {...}`,
  inline `\addplot table {...}`, `\addplot table {file.dat}` (read the named file from the package),
  and TikZ `\draw plot coordinates`/`\fill (x,y) circle` lists. These are the exact values the author
  plotted, at full precision.
- **Data files in the package**: `.csv`, `.tsv`, `.dat`, `.txt` (numeric only), `.xlsx`, `.mat`,
  `.npy` through `sources/tabular.py`.
- **Link and seed harvest** (no screening, just records, same pass): every GitHub, Zenodo, figshare,
  OSF, Dryad, Dataverse and Kaggle URL; every seed the TeX states ("seed 42", `seed=1234`).

### Stage B: vector figures
- Figure PDFs through `sources/pdf_vector.py` (the PMC PDF screen's reader, vector markers only, with
  the jitter rule).
- EPS and PS converted to PDF with Ghostscript first (`gs -dSAFER -dEPSCrop -sDEVICE=pdfwrite`, in a
  forked child with a time and memory cap; gs 10.02.1 is installed), then the same reader. EPS keeps
  the drawing order, so the ordered matchers apply.
- SVG through `sources/svg.py`.
- Identical files are screened once: the `sha256` column lets the run skip a figure already seen in
  another paper (shared logos, journal templates, re-submitted figures).
- PDF-only submissions (~8%, about 250k papers): the paper PDF is the package's only file. Run it as
  in the PMC PDF screen (vector markers plus the PDF-text tables).

### Stage C: linked repositories and data deposits (separate download, needs approval)
- From the Stage A link list, take the GitHub repositories and Zenodo/figshare/OSF/Dryad records.
- List each repository's files first (GitHub tree API, Zenodo record API) and download only data files
  (`.csv .tsv .xlsx .xls .dat .txt .npy .npz .mat .h5 .parquet .rds .sav .dta`) under a size cap, plus
  the code files for the seed harvest. No full clones.
- Screen with the existing file-set runner (`corpus/fileset.py`).
- **Seed-targeted check:** where the paper's code or TeX names a seed (`np.random.seed(7)`,
  `torch.manual_seed(...)`, `set.seed(...)`, `rng(...)`), test that paper's sequences against that seed
  in every generator, at full length and without the index. That catches seeds the index does not hold.
- Size is unknown. Pilot on 1,000 repositories to measure bytes per repository and hits before
  proposing the rest. GitHub's API allows 5,000 requests an hour with a token, so listing ~450k
  repositories takes about 4 days on its own.

### Held back
- **Raster plots** (PNG/JPG, 11M files): order-free matching costs about a second per sequence, so the
  whole set is out of reach. As in the PMC PDF screen, keep them for later, possibly only for papers
  already flagged.
- **Spectra, image duplication and vector-noise analyses**: separate projects. They should reuse the
  same shard reader (§4) and the deduplicated figure list from Stage B.

## 4. Code to write

- `rngdetect/corpus/arxiv_src.py`: read a shard one row group at a time (pyarrow ≥ 25), group rows into
  papers (a paper can cross a row-group boundary), hand each unit's files to the parsers as in-memory
  bytes, write any file a reader needs on disk to a private temp folder and delete it after the unit.
  Units of about 200 papers (roughly 15k units), with the same `.jsonl` / `.stats.json` / `.done`
  output and resume as the other corpus runners, through `europepmc.run_units`.
- `--stage tables|figures` flag, so Stage A can run, be exported and triaged before Stage B starts.
- `sources/tex_tables.py`, `sources/tex_plots.py`, a Ghostscript EPS step, and `scripts/arxiv_links.py`
  (link and seed list to CSV).
- `rngdetect arxiv-src` CLI command, tests on a handful of real packages (with `\input`, siunitx,
  pgfplots table files, EPS).
- **Environment:** the project's Python has pyarrow 19.0.0, which cannot read these shards. Upgrade
  pyarrow in that environment to ≥ 25 (check the other projects that share anaconda base first) or run
  the screen from a separate venv with rngdetect, PyMuPDF and pyarrow 25.

## 5. Generators

The index now covers NumPy (legacy and Generator), Python `random`, R, MATLAB, Stata and SPSS (VBA is
opt-in). For arXiv, in proposed order:
1. **PyTorch CPU** (`torch.manual_seed`, `torch.rand`/`randn`): MT19937 but its own float and normal
   transforms, so NumPy's streams do not cover it.
2. **C++ `<random>`**: `std::mt19937` / `mt19937_64` with libstdc++'s `normal_distribution` (Marsaglia
   polar) and `uniform_real_distribution`; also `std::default_random_engine` (minstd).
3. **Julia**: Xoshiro256++ (1.7 and later) and MersenneTwister (earlier), `rand` / `randn`.
4. Later, if the pilot suggests them: gfortran `random_number`, glibc `rand()`, ROOT `TRandom3`, GSL,
   JAX. Mathematica needs a licence to generate reference streams.

Start the pilot with the existing index, and add 1–3 before the full run. Each new stream type raises
the evidence margin a little.

## 6. Statistics and triage

- **Margin.** `CORPUS_MARGIN` = 36 bits assumes about 4e7 sequences. Stage A alone may give 1e8–1e9
  sequences, so raise it to roughly `10 + log2(N)` with N counted in the pilot (about 37–40).
- **Jitter and other known false positives:** the PMC rules carry over (jitter → tier 3, not exported).
- **Disclosure triage** for every surviving hit (API-billed Sonnet agent, like the reuse triage). It
  reads the caption, the paragraph that cites the table or figure, the methods and the data-availability
  text, and labels the hit:
  - simulated, synthetic or illustrative, and the paper says so (expected; kept in the run, not exported);
  - presented as measured data (lead);
  - unclear.
  arXiv categories help here (stat.*, cs.LG and hep-ph simulation are expected; q-bio, physics.med-ph,
  astro-ph observations, cond-mat experiments and econ are not). That needs the arXiv metadata file
  (`gs://arxiv-dataset/metadata-v5/`, a few GB, free; ask before downloading).
- **Version check for leads:** stream the other versions' PDFs from `gs://arxiv-dataset` (free) to see
  whether a matching figure or table changed between versions, and look for a journal DOI.

## 7. Pilot, then full run

**Pilot:** the same 16 shards as the census (1%, ~33k papers, 96 GB).
- Stage A and Stage B, existing index, 6 workers.
- Measure papers per second per stage, sequences per paper, hits by kind, and the false-positive types.
- Hand-review every hit before any export.

**Full run**, if the pilot is clean (estimates to be replaced by the pilot's numbers):
- Stage A: reading 6.5 TB sequentially at 150–250 MB/s takes 8–12 h of disk time, and parsing TeX is
  cheap. About 1–2 days.
- Stage B: about 21M figure files before deduplication. At 0.1–0.3 s each on 8 workers, that is roughly
  3–9 days, with EPS conversion adding to it.
- Run as `systemd-run --user` with Nice 15, CPUWeight 20, IO best-effort 7, a MemoryMax cap, one math
  thread per worker, and `rngdetect-mem-watchdog` running. Output goes to
  `/media/dan/24tb/rngdetect_runs/arxiv_*` (4.8 TB free there; the NVMe has only 130 GB, so no temp
  files there beyond one unit's).
- Machine: 20 cores, 62 GB RAM, one RTX 5090. Nothing else of ours is running now.

**Export:** a new webapp project folder `rng_arxiv_screen` under `forensic_metascience_papers`, papers
keyed by the arXiv DOI (`10.48550/arXiv.<id>`). The paper PDF is fetched from GCS for exported papers
only. Reproduction repos as for PMC findings.

## 8. Decisions for Dan

1. Build Stage A first (TeX tables, plotted numbers, data files, link and seed list) and run the 1%
   pilot, then decide on Stage B?
2. Upgrade pyarrow in the project environment, or use a separate venv for the arXiv screen?
3. Add PyTorch, C++ `<random>` and Julia streams before the full run (after the pilot)?
4. Stage C: approve a 1,000-repository GitHub/Zenodo pilot download later (needs a GitHub token)?
5. Download the arXiv metadata file (a few GB) for categories, used in triage?
