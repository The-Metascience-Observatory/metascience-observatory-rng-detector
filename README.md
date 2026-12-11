# rngdetect

*Built at the [Metascience Observatory](https://metascienceobservatory.org/). [View the Metascience Observatory's findings using this code here](https://metascienceobservatory.org/scaling-forensic-metascience/findings)*

*[To support further development of this code and future work on auditing the scientific literature at scale using custom tools, please considering donating.](https://metascienceobservatory.org/#donate)*

`rngdetect` screens figures, tables and data files for values that are, point for point, the
output of a seeded random-number generator. A hit means the numbers came from a call such as
`np.random.seed(42); np.random.normal(...)` and not from a measurement.

It reads PDF and SVG figures, images, spreadsheets, statistics-package files and the tables in a
paper's text, and checks them against precomputed streams of 18 generators (NumPy, Python
`random`, R, MATLAB, Stata, SPSS, Excel VBA and the Excel Analysis ToolPak) at 1,105 seeds.

A hit shows where the values came from. It does not show intent: simulated data is often
disclosed, and a plot's jitter is usually seeded. Whether a paper presents generated values as
measured ones is for a person to judge.

The method generalises a [PubPeer](https://pubpeer.com) analysis of Wang et al., *Nature Biomedical
Engineering* 2026 (doi 10.1038/s41551-026-01666-y), which showed that the "individual participant"
dots of one figure were `np.random.seed(42)` draws. That analysis replayed one guessed program.
`rngdetect` needs no guess: it searches every point cloud and numeric column against every indexed
stream.

## Quick start: screen a paper with fetchpdf

[fetchpdf](https://github.com/The-Metascience-Observatory/fetchpdf) downloads a paper from its DOI
or PMID together with its supplementary files (SI/SM) and linked data deposits, all into one folder.
`rngdetect screen` then reads every file in that folder.

```bash
pip install fetchpdf
pip install -e .                       # this repository
rngdetect build-index --jobs 12        # once: every generator and seed, about 12 GB

# 1. Download the paper, its XML full text, SI/SM files and linked datasets into
#    papers/my_project/<doi>/ (one folder per paper, one folder per project)
fetchpdf 10.1038/s41551-026-01666-y -o papers/my_project --make-subfolder \
    --get-xml-or-html-and-pdf --pull-supplementary --download-data-artifacts

# 2. Screen the folder
rngdetect screen papers/my_project/10.1038--s41551-026-01666-y --out runs/paper

# 3. Rank the hits, then show the generating calls for one file
rngdetect summary runs/paper
rngdetect verify runs/paper/<file>.<hash>.json --table
```

- **What gets screened:** the folder is walked recursively, so the paper's PDF (plot markers and
  text tables), the JATS XML or HTML tables, the SI spreadsheets, Word files, statistics files and
  archives, and the deposits under `<doi>_data_artifacts/` are all read. fetchpdf's `.json`
  manifests and Markdown files are skipped.
- **fetchpdf setup:** set `EMAIL=you@example.org` in a `.env.local` file or the environment
  (Unpaywall requires it). For papers your library subscribes to, run `fetchpdf fetchcookies`
  first; for SI the publisher APIs miss, add `--fetch-everything`. See the
  [fetchpdf README](https://github.com/The-Metascience-Observatory/fetchpdf#readme).
- **Many papers:** give fetchpdf a CSV with a `DOI` column (`fetchpdf papers.csv -o papers/my_project
  --make-subfolder ... -w 4`), then screen the project folder with
  `rngdetect screen papers/my_project --out runs/batch --jobs 16`. Raise `--margin-bits` to 10 + log2(number
  of sequences) for a large set, or use `rngdetect fileset` ([docs/corpus_runs.md](docs/corpus_runs.md)).

### Review the hits in the webapp

The rapid-review workbench of the
[forensic-metascience-ai-toolkit](https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit)
shows each hit beside the paper's PDF, with the evidence, the replay snippet and a decision to
record. It needs a clone of the toolkit, its local findings database and Node.js 20.9 or newer.

```bash
# Once: install the toolkit and set up its database
TK=$HOME/forensic-metascience-ai-toolkit
git clone https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit $TK
pip install -e $TK && metascience db-setup
PY=$(metascience python)               # the interpreter the toolkit runs under

# 4. Write the run into the paper folders (<paper>/forensic_review_rng/) and push it to the database
metascience fetch-metadata --project-dir papers/my_project    # metadata.json: title, authors, journal
$PY -m pip install jsonschema           # the export validates against the findings schema
PYTHONPATH=$TK/src:. $PY -m rngdetect.cli export-workbench runs/paper papers/my_project --push

# 5. Start the webapp
cd $TK && $PY -m forensic_metascience_ai_toolkit.workbench.service --migrate
cd webapp && npm install && npm run dev                        # http://localhost:3100
```

In the webapp:

1. Set the papers root to the folder that holds the project (`papers/` here) and click
   **Set root and scan**, so the PDF or XML can be shown. Set your name in the header.
2. Open `/project/my_project/detector/rng_track`: every hit of the project, strongest first (tier,
   then excess bits). Filter by `undecided` or `decided`.
3. Click a row. The paper page opens at the page of that hit, with the PDF region (or table
   cells) highlighted, and shows the generator, seed, stream position, tier, evidence, the
   observed values beside the generated ones, and the replay snippet.
4. Record a decision: true issue, disclosed or legitimate simulation, legitimate random algorithm,
   parse artefact, or unsure. Decisions are stored locally and synced to the shared database;
   nothing is published. Mark the paper reviewed with its own button when you are done.

Every RNG row is quarantined (severity 3 for tier 1, 2 for tier 2): a match shows the values came
from a seeded generator, not that the paper misrepresents them. The rng run is a component run,
shown beside any full toolkit review of the paper, never in place of it. The toolkit has its own
license (free for noncommercial use). More: [docs/review_and_export.md](docs/review_and_export.md#viewing-findings-in-the-workbench)
and the webapp's [README](https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit/blob/main/webapp/README.md#rng-findings-and-other-detector-tracks).

## Install

Python 3.10 or later.

```bash
pip install -e .
```

Optional extras, for example `pip install -e ".[gpu,dev]"`:

| extra | adds | for |
|---|---|---|
| `gpu` | PyTorch, Triton | `--gpu` and the corpus screens |
| `corpus` | DuckDB, PyArrow | `arxiv-src`, `pmc-pdfs` and the data-reuse scan |
| `ocr` | pytesseract | rejecting text in raster figures |
| `workbench` | jsonschema | `export-workbench` and `replay-kits` |
| `dev` | pytest, matplotlib, DuckDB, PyArrow | the tests and the benchmark |

Optional programs, each used only if present: `Rscript` (R streams when the index is built),
`unrar` and `7z` (archives), `soffice` (`.doc` files), `tesseract` (rejects text in raster
figures), `octave` (checks MATLAB replay scripts).

## Try it on test figures

Build an index once, then screen files against it.

```bash
# A small index to try it out: NumPy and Python, seeds 0-99 plus the common ones (about 15 s, 1.1 GB)
rngdetect build-index --generators numpy_,python_random --max-seed 99 --jobs 8

# Make test figures with known seeds, and screen one
python benchmark/make_positives.py benchmark/out
rngdetect screen benchmark/out/fig5_seed42.pdf
```

Each hit is one line: tier, page, axis, generator, seed, position in the stream (`offset`), number
of points (`n`) and the evidence beyond the search size (`excess_bits`). Here, 300 plotted x values
are draws 706 to 1005 of NumPy's seed-42 normal stream:

```
benchmark/out/fig5_seed42.pdf: 20 sequences, 162 hits, 16.81s
  tier 1 ordered page 1  p1-fam0  axis=x [family] role=data numpy_legacy:normal:even seed=42 offset=706 n=300 rel_resid=7.8e-07 excess_bits=2979
```

The full index covers every generator at every seed and takes about 12 GB in
`~/.cache/rngdetect/index` (set `RNGDETECT_INDEX` to move it):

```bash
rngdetect build-index --jobs 12
```

To screen a folder and look at the results:

```bash
rngdetect screen papers/ --out runs/x --jobs 16      # one JSON per file; rerun to resume
rngdetect summary runs/x --csv runs/x.csv            # ranked table of hits
rngdetect verify runs/x/paper.pdf.<hash>.json --table   # the generating calls, and each value beside its draw
```

## How it works

1. **Extract sequences.** Plotting libraries write markers in data order, and PDF and SVG keep
   that order, so each marker family gives its x and y coordinates as ordered sequences. Each
   numeric column of a table or data file is a sequence too.
2. **Match up to scale and offset.** A plotted coordinate is a + b·value, and a draw is
   loc + scale·z, so the observed numbers are a straight-line image of the generator's standard
   stream. No axis calibration is needed.
3. **Look up, then verify.** Four consecutive values give a fingerprint that does not depend on
   scale or offset. Fingerprints are looked up in the index, and each candidate is verified by a
   least-squares fit and grown into a block.
4. **Other passes** cover what fingerprints cannot: rounded columns (correlation scan), shuffled
   or sorted values and raster images (order-free matching), a trend plus noise (`y = 2*x + 1 +
   noise`), and scatter points without drawing order (paired x, y matching).
5. **Accept only surprising matches.** A match must carry at least 10 bits of evidence beyond the
   size of the search that found it, so fewer than 1 in 1,000 searches gives a chance hit.

Hits are ranked in three tiers:

| tier | meaning |
|---|---|
| 1 | an ordered match on a data axis with 20 or more points and at least 30 bits to spare |
| 2 | other ordered matches, and strong order-free matches |
| 3 | a match on a plot's jitter axis (a seed disclosed, nothing wrong), and weak order-free matches |

Every hit records the generator, seed, stream position, fit, residuals, evidence, the observed
and generated values, and a snippet that regenerates them. Details: [docs/method.md](docs/method.md).

## What is covered

| generator | seeding | how the streams are made |
|---|---|---|
| NumPy legacy | `np.random.seed`, `RandomState`; also SciPy `rvs` | generated |
| NumPy `Generator` | `default_rng` (PCG64), `Generator(MT19937(seed))` | generated |
| Python `random` | `random.seed` | generated |
| R | `set.seed` (Mersenne-Twister, inversion) | generated with `Rscript` |
| MATLAB | `rng(seed)`, `rng('default')`, a fresh session; the legacy `'state'` and `'seed'` generators | `rand` generated; `randn` and the legacy generators from a MATLAB export |
| Stata | `set seed` (mt64 and kiss32), a fresh session | `runiform()` and `invnormal(runiform())` generated; `rnormal()` from a Stata export |
| SPSS | `SET SEED`, `SET RNG=MT MTINDEX` | from an SPSS export |
| Excel VBA `Rnd` | `Randomize`, `Rnd(-s)`, unseeded | generated; left out of the default index |
| Excel Analysis ToolPak | Random Number Generation with a seed, Windows and Mac | generated |

- **Distributions:** uniform and normal draws, at any location and scale.
- **Seeds:** 0 to 1023, plus the ones people type (42, 123, 1234, 12345, the years 1990 to 2030,
  31415, ...) and each program's default seed.
- **Exports:** the MATLAB, Stata and SPSS exports are not in this repository. Without one, its
  streams are skipped when the index is built.

Details, and what is not covered: [docs/generators.md](docs/generators.md).

Inputs, chosen by file extension:

- **Figures:** PDF and SVG (vector markers, in drawing order); PNG, JPEG, TIFF, BMP, WebP and GIF
  (marker detection, order-free and paired matching only).
- **Tables in a paper's text:** JATS or Elsevier XML, HTML, PDF, and Word (`.docx`, `.doc`).
- **Data files:** xlsx, xlsm, xlsb, xls, csv, tsv, txt; SPSS, Stata and SAS files; R (`.rds`,
  `.RData`); MATLAB (`.mat`).
- **Archives:** zip, rar, 7z, tar and gz, opened two levels deep.

Details: [docs/inputs.md](docs/inputs.md).

## Commands

Run as `rngdetect` or `python -m rngdetect.cli`. Each command has `--help`.

| command | purpose |
|---|---|
| `build-index` | generate the streams and their fingerprints (once) |
| `extract FILE` | list the sequences a file yields, without matching |
| `screen FILE_OR_FOLDER ...` | screen files and print hits; with `--out`, a resumable run with one JSON per file |
| `summary RUN` | rank a run's hits (`--csv`, `--min-tier`) |
| `verify RESULT.json` | print the generating calls for a result; `--table` adds each value beside its draw |
| `coverage RUN` | the share of a run's files with usable vector, raster or tabular input |
| `europepmc`, `pmc-sheets`, `pmc-pdfs`, `arxiv-src`, `fileset` | corpus screens ([docs/corpus_runs.md](docs/corpus_runs.md)) |
| `review-tables`, `replay-kits`, `export-workbench` | review and export hits ([docs/review_and_export.md](docs/review_and_export.md)) |
| `matlab-seeds`, `matlab-check`, `stata-seeds` | help with the MATLAB and Stata exports |

Options of `screen`:

| option | effect |
|---|---|
| `--gpu` | propose candidates on a CUDA GPU (about 10 times faster on the test files); every candidate is still verified on the CPU, and both backends return the same hits. Each worker holds about 2 GB of GPU memory, so use few `--jobs` |
| `--deep` | run the order-free, rounded-column, trend and paired passes at every indexed seed, not only the 32 most common. Slow without `--gpu` |
| `--index DIR` | screen against another index |
| `--matchers LIST` | choose passes: `ordered`, `sorted`, `trend`, `paired` (default: all four with `--gpu`, the first three without) |
| `--margin-bits N` | the evidence margin (default 10). For a set of N sequences use 10 + log2(N) |
| `--jobs N`, `--nice N` | worker processes (default: half the CPUs) and their niceness |

A file gets 600 s. On a timeout the result keeps the hits found so far and says so in `error`.

## Corpus screens

`europepmc`, `pmc-sheets`, `pmc-pdfs` and `arxiv-src` screen a whole corpus (Europe PMC tables,
PMC supplementary spreadsheets, PMC article PDFs, arXiv source packages) on a GPU, resumably, with
a higher margin (36 or 37 bits) so that the expected number of chance hits over the whole corpus
stays below about 1 in 1,000. They need a local copy of the corpus. `fileset` does the same for
any folder of paper folders and needs none. See [docs/corpus_runs.md](docs/corpus_runs.md).

## Tests and benchmark

```bash
python -m pytest tests -q
python benchmark/make_positives.py benchmark/out
python benchmark/run_benchmark.py benchmark/out      # needs the full index; about 10 minutes
```

The tests build a small index in a temporary folder. The benchmark has 26 synthetic cases with
known seeds (figures as PDF, SVG, PNG and JPEG; xlsx and csv columns; shuffled, sorted, rounded
and trend-plus-noise data; negatives). Its expected results are in
[docs/method.md](docs/method.md#benchmark).

## Limits

- Only vector figures carry drawing order. Raster figures go through the weaker order-free and
  paired passes, and dense or overlapping markers are lost.
- Generators, seeds and distributions outside the index are misses. So are values transformed
  other than by scale and offset (lognormal data on a log axis is fine) and smooth trends that are
  not polynomial.
- Rounded columns are checked only against the 32 most common seeds unless `--deep` is given, or
  the file type names its program (a `.dta` file is checked against Stata's generators at every
  seed).
- The order-free pass needs every value of a block, so a few lost markers defeat it.
- Fixed offsets or other relations between columns of a spreadsheet are a different detector and
  are not implemented here.

## Documentation

| file | contents |
|---|---|
| [docs/method.md](docs/method.md) | matching passes, acceptance rule, tiers, GPU, index layout, benchmark |
| [docs/generators.md](docs/generators.md) | every generator and stream type, seeds, exports, what is not covered |
| [docs/inputs.md](docs/inputs.md) | how each file type is read, and its limits |
| [docs/corpus_runs.md](docs/corpus_runs.md) | the corpus screens and the data-reuse scan |
| [docs/review_and_export.md](docs/review_and_export.md) | table reviewer, replay kits, reproduction repositories, workbench export, scripts |

`docs/` also holds three dated planning notes (`arxiv_screen_plan.md`, `phase3_pdf_plan.md`,
`reproduction_repo_rollout.md`), and `prompts/` the prompts of the triage and reproduction agents.

## Citing and License

If you use `rngdetect`, please cite it; [CITATION.cff](CITATION.cff) has the details, and GitHub's
"Cite this repository" button formats them.

Licensed under [Apache-2.0](LICENSE), developed by the Metascience Observatory. If you
redistribute the code or a modified version, keep the [NOTICE](NOTICE) file with it.
