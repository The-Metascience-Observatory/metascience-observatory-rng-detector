# rngdetect

*Built at the [Metascience Observatory](https://metascienceobservatory.org/). [View the Metascience Observatory's findings using this code here](https://metascienceobservatory.org/scaling-forensic-metascience/findings)*

*[To support further development of this code and future work on auditing the scientific literature at scale using custom tools, please considering donating.](https://metascienceobservatory.org/#donate)*

`rngdetect` screens figures, tables and data files for values that are, point for point, the
output of a seeded random-number generator. After AI screening, a "finding" means the numbers came
from a call such as `np.random.seed(42); np.random.normal(...)`, but there was no innocent use and
the numbers were presented as a measurement in the paper without disclosure that they were
simulated.

**[Before using the detector, please read this article on how false positive control works. Talk
with your AI agent to set the threshold so the chance of a statistical false positive is very low
across the entire corpus of works you plan to scan. The article also explains what the "borderline
disclosure issue" classification means.](https://metascienceobservatory.org/docs/rng-false-positive-control)**

It reads PDF and SVG figures, images, spreadsheets, statistics-package files and the tables in a
paper's text, and checks them against precomputed streams of 18 generators (NumPy, Python
`random`, R, MATLAB, Stata, SPSS, Excel VBA and the Excel Analysis ToolPak) at 1,105 seeds.

A hit shows where the values came from. It does not show intent: simulated data is often
disclosed, and a plot's jitter is usually seeded. Whether a paper presents generated values as
measured ones is for a person to judge. I recommend asking an AI agent to review the outputs and
let you know if any are problematic undisclosed usage: this repository's agents do that and build a
reproduction repo for each finding (see
[AI screening and reproduction repos](#ai-screening-and-reproduction-repos)).

The method generalises a [PubPeer](https://pubpeer.com) analysis which showed that the "individual participant"
dots of a paper's figures were due to  `np.random.seed(42)` draws. That analysis replayed one guessed generator and seed.
`rngdetect` scales this up by searching a large, but still finite set of generators and seeds. 
[Read more about the backstory behind this code here](https://moreisdifferent.blog/p/detecting-random-number-generator) 

This code runs fastest on a GPU, and is mainly optimized for GPU, not CPU. 

## Quick start: how to download papers + SI/SM/data with fetchpdf and run the rngdetect code, AI screening and reproduction repos

[fetchpdf](https://github.com/The-Metascience-Observatory/fetchpdf) downloads a paper from its DOI
or PMID together with its supplementary files (SI/SM) and linked data deposits, all into one folder.
`rngdetect screen` then reads every file in that folder.

```bash
pip install fetchpdf
pip install -e .                       # this repository
rngdetect build-index --jobs 12        # once, about 12 GB (a 1 GB trial index: "Try it on test figures")

# 1. Download the PDF, the XML full text, the SI/SM files and the linked datasets into
#    papers/my_project/<doi>/ (one folder per paper, inside one folder per project)
fetchpdf 10.1038/s41551-026-01666-y -o papers/my_project --make-subfolder \
    --get-xml-or-html-and-pdf --download-data-artifacts

# 2. Screen the paper's folder
rngdetect screen papers/my_project/10.1038--s41551-026-01666-y --out runs/paper

# 3. Rank the hits, then show the generating calls for one file
rngdetect summary runs/paper
rngdetect verify runs/paper/<file>.<hash>.json --table
```

- **What gets screened:** every supported file in the folder and its subfolders: the PDF (plot
  markers and text tables), the XML or HTML tables, the SI spreadsheets, Word files, statistics
  files and archives, and the deposits under `<doi>_data_artifacts/`. fetchpdf's `.json` manifests
  and Markdown files are skipped.
- **fetchpdf setup:** set `EMAIL=you@example.org` in a `.env.local` file or the environment
  (Unpaywall requires it). `--download-data-artifacts` includes the SI files
  (`--pull-supplementary`) and linked datasets. For papers that are not open access but your library
  subscribes to, run `fetchpdf fetchcookies` first. See the [fetchpdf README](https://github.com/The-Metascience-Observatory/fetchpdf#readme).
- **To download and run on many papers at once:** give fetchpdf a CSV with a `DOI` column in place of the DOI, and
  screen the project folder: `rngdetect screen papers/my_project --out runs/batch --margin-bits auto`. With
  `auto`, the margin becomes 10 + log2(number of sequences) over the whole set, so a large set does
  not collect chance hits; weaker hits are kept aside in each result's `hits_below_margin`.

### Review the hits in the webapp

The workbench of the
[forensic-metascience-ai-toolkit](https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit)
shows each hit beside the paper, with its evidence and a decision to record. It needs the toolkit
(free for noncommercial use), PostgreSQL for the toolkit's findings database, and Node.js 20.9 or
later.

```bash
# Once: install the toolkit in the same Python environment, and set up its database
TK=~/forensic-metascience-ai-toolkit
git clone https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit $TK
pip install -e $TK jsonschema          # a large install: it pulls docling and PyTorch
metascience db-setup                   # asks a few questions; needs PostgreSQL

# 4. Write the run into the paper folders (<paper>/forensic_review_rng/) and push it to the database
metascience fetch-metadata --project-dir papers/my_project    # metadata.json: titles, authors, journal (step 6 needs it)
rngdetect export-workbench runs/paper papers/my_project --push

# 5. Start the webapp
python -m forensic_metascience_ai_toolkit.workbench.service --migrate
cd $TK/webapp && npm install && npm run dev                    # http://localhost:3100
```

Then, in the browser:

1. On the home page, enter the absolute path of `papers/` as the papers root and click **Set root
   and scan**. If the webapp already has a papers root, add `papers/my_project` under **Local
   files** instead. Set your name in the header.
2. Open `http://localhost:3100/project/my_project/rng`. It lists every hit of the project,
   strongest first. A new run can take 30 s to appear.
3. Click a hit. The paper opens with the matched region or table cells highlighted, and the hit
   shows its generator, seed, stream position, the observed values beside the generated ones, and
   the replay snippet.
4. Record a decision: true issue, disclosed or legitimate simulation, legitimate random algorithm,
   parse artefact, or unsure. Nothing is published from the webapp.

If the toolkit is installed in a different Python environment, run step 4's export with that
interpreter: `PYTHONPATH=$TK/src:. $(metascience python) -m rngdetect.cli export-workbench ...`.
Details: [docs/review_and_export.md](docs/review_and_export.md#viewing-findings-in-the-workbench)
and the [webapp README](https://github.com/The-Metascience-Observatory/forensic-metascience-ai-toolkit/blob/main/webapp/README.md#rng-findings-and-other-detector-tracks).

### AI screening and reproduction repos

After step 4, each paper with hits has `forensic_review_rng/findings.v2.json` and a
`metadata.json` (from `metascience fetch-metadata`; the driver skips folders without one). One driver,
`scripts/run_repo_agents.py`, then runs headless AI agents over the project folder. It needs the
[Claude Code](https://claude.com/claude-code) CLI (`claude`), logged in. By default it uses Claude
Opus 5.5 on the logged-in subscription (`--auth api` uses an API key instead). For pushing to GitHub
it also needs `gh`, logged in. Run the driver with the Python that has rngdetect installed: the
agents use that same interpreter (set `RNGDETECT_PYTHON` to give them another), and the prompts get
it and this checkout's location filled in, so it works from any folder on Linux or macOS.

```bash
# 6. AI screening (triage) and reproduction repos, one pass over the project
python scripts/run_repo_agents.py papers/my_project --dry-run       # list what it would do
RNG_AUTODRAFT=0 python scripts/run_repo_agents.py papers/my_project --once --no-push
```

1. **Triage (AI screening).** An agent runs [prompts/triage_agent.md](prompts/triage_agent.md)
   on each new paper. It reads the paper and the matched values and writes `rng_triage.md`. The
   note starts with one `Verdict:` line, and the folder moves to match it:

   | Verdict | meaning | folder |
   |---|---|---|
   | `finding` | presented as measured data or results, with no disclosure | stays at the top level |
   | `borderline` | the disclosure is unclear or weak | stays at the top level |
   | `disclosed_use`, `other_innocent` | the paper says or shows the values are generated | `likely_innocent/` |
   | `plot_jitter`, `graphic_element`, `loose_fit` | an artefact of the screen | `screen_artefacts/` |

2. **Reproduction repo.** Each `finding` or `borderline` paper gets an agent running
   [prompts/reproduction_repo_agent.md](prompts/reproduction_repo_agent.md). It checks the
   triage again and builds a self-contained git repository inside the paper folder, which does not
   need `rngdetect`. The repo holds the published values, `replay.py` (and `replay.R` or `replay.m`
   where they apply), `compare.csv`, `checks.py` and a README that explains the finding and how to
   reproduce it. `scripts/check_repo.py` must pass before the repo counts as done. A paper that fails
   twice is listed in `runs/repo_agents/human_queue.txt`.
3. **Push.** Without `--no-push`, the driver creates each passing repo as a **private** repository
   in the [Metascience-Observatory-Reproductions](https://github.com/Metascience-Observatory-Reproductions)
   organisation and pushes it. Agents cannot reach GitHub; only the driver pushes. A repo is made
   public by hand, once the authors and journal have been contacted.

- **Logs:** each agent run gets a log in `runs/repo_agents/logs/` and a row in
  `runs/repo_rollout.csv`; folder moves are in `runs/repo_agents/moves.tsv`.
- **Running continuously:** without `--once`, `--follow UNIT ...` repeats a pass every
  `--interval` seconds while those systemd `--user` units (a running screen, say) are active.
- **Re-review:** `--rereview LIST` (folder names, one per line) has the triage agent decide those
  papers again; the old notes are kept in `runs/repo_agents/rereview/`.
- **Email drafts:** with the toolkit installed, the driver also starts a draft email for each new
  repo (the toolkit's `draft_batch`; nothing is sent). The draft starts after the repo has passed
  the QA gate, so it covers what the repo agent found beyond the screen's hit; a repo that fails
  the gate gets no draft. `RNG_AUTODRAFT=0` turns this off.
- The verdicts are the AI's. Check `rng_triage.md` and the repo's README before you act on a
  finding: read the paper's methods and any code it links to.
- To [test alternative explanations](docs/defend.md) for an existing match, run
  `python -m rngdetect.defend` with a review plan and measurements. This optional check
  leaves the verdict and paper folder unchanged.

Details: [docs/review_and_export.md](docs/review_and_export.md#reproduction-repositories) and the
driver's docstring (`python scripts/run_repo_agents.py --help`).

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
| `dev` | pytest, pytest-xdist, matplotlib, DuckDB, PyArrow | the tests and the benchmark |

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
- **Date seeds (off by default):** `rngdetect build-index --date-seeds` builds a second index
  (about 4.5 GB, under a minute) of every day from 2020 to 2027 typed as a seed, as `20250909` and
  as `250909`, for NumPy (`default_rng` and legacy), R and Python uniform streams, first 4,000
  draws. `screen`, `fileset`, `pmc-sheets`, `europepmc` and `arxiv-src` search it only when given
  `--date-seeds`: a second pass over the same input, at one more bit of margin, with its results
  in `<out>/date_seeds/`. `pmc-pdfs` does not take the flag (it streams its files and would fetch
  them twice).
- **Exports:** the MATLAB, Stata and SPSS exports are not in this repository. Without one, its
  streams are skipped when the index is built.

Details, and what is not covered: [docs/generators.md](docs/generators.md).

Inputs, chosen by file extension:

- **Figures:** PDF and SVG (vector markers, in drawing order). With `--raster` also PNG, JPEG,
  TIFF, BMP, WebP and GIF files and the images inside PDFs (marker detection, order-free and
  paired matching only). Raster figures are off by default: see Limits.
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
| `matlab-seeds`, `matlab-check`, `stata-seeds`, `stata-check` | help with the MATLAB and Stata exports |

Options of `screen`:

| option | effect |
|---|---|
| `--gpu` | propose candidates on a CUDA GPU (about 10 times faster on the test files); every candidate is still verified on the CPU, and both backends return the same hits. Without a usable CUDA device it warns and runs on the CPU. Each worker holds about 2 GB of GPU memory, so use few `--jobs` |
| `--deep` | run the order-free, rounded-column, trend and paired passes at every indexed seed, not only the 32 most common. Slow without `--gpu` |
| `--index DIR` | screen against another index |
| `--raster` | also read raster figures: image files and the images embedded in PDFs. Off by default |
| `--matchers LIST` | choose passes: `ordered`, `sorted`, `trend`, `paired`, `column-pairs` (default: all five with `--gpu`, all but `paired` without). `column-pairs` screens differences and ratios of neighbouring spreadsheet columns, which finds a column that is another plus, or times, generated noise; `pmc-sheets`, `fileset` and `arxiv-src` do it with `--column-pairs` |
| `--margin-bits N` | the evidence margin (default 10). For a set of N sequences use 10 + log2(N), or `auto` to have it worked out at the end of the run (summary in `<out>/margin.json`) |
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

The tests build a small index in a temporary folder. They run in parallel (pytest-xdist): one
worker per core, leaving 4 cores and 8 GiB of memory free, at lower CPU priority (about 1.5 minutes
on a 20-core machine, against 4.5 serially). `RNGDETECT_TEST_WORKERS=N` sets the number of workers;
`-n 0` runs them serially. The benchmark has 26 synthetic cases with
known seeds (figures as PDF, SVG, PNG and JPEG; xlsx and csv columns; shuffled, sorted, rounded
and trend-plus-noise data; negatives). Its expected results are in
[docs/method.md](docs/method.md#benchmark).

## Limits

- Only vector figures carry drawing order. Raster figures go through the weaker order-free and
  paired passes, and dense or overlapping markers are lost. They are read only with `--raster`:
  marker detection in images is tested on generated plots and on one published JPEG known in
  advance, and no screen has yet found a paper through it. Without `--raster` a folder's image
  files are not screened (the log says how many) and images inside PDFs are not read.
- Generators, seeds and distributions outside the index are misses. So are values transformed
  other than by scale and offset (lognormal data on a log axis is fine) and smooth trends that are
  not polynomial.
- Rounded columns are checked only against the 32 most common seeds unless `--deep` is given, or
  the file type names its program (a `.dta` file is checked against Stata's generators at every
  seed).
- A block of rounded values that starts part-way down a column is found from about 48 values
  (more on columns longer than about 400 rows), and only by `rngdetect screen`: the corpus
  screens align a rounded column's leading values only.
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
