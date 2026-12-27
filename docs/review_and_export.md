# Reviewing and exporting hits

What happens to a hit after a screen: the HTML table reviewer, replay kits, reproduction
repositories and the export to the forensic-metascience workbench. The export, the replay-kit
command and several scripts need the Metascience Observatory's `forensic-metascience-ai-toolkit` on
`PYTHONPATH`, and `jsonschema` (the `workbench` extra). `rngdetect verify` needs neither.

## Table reviewer

    rngdetect review-tables --run runs/europepmc_tables_v2 \
        --triage runs/europepmc_tables_v2_review.csv --out runs/europepmc_tables_v2_reviewer.html

This builds one self-contained HTML page with no network access, one card per article.
- The page shows each hit table re-extracted in full from its shard. Matching cells are
  highlighted, and cells outside rounding are outlined.
- Click a hit to see its observed and generated values side by side. Each hit also has its
  replay snippet.
- The page also shows the caption, footnotes, the paragraphs citing the table, and sentences
  about simulation.
- Article context comes from `RUN/review_context.json` (`--context`; not written by `rngdetect`
  itself, and the page is built without it when the file is absent).
- Verdicts are saved in the browser:
  - Shortcuts: `1`–`5` set a verdict, `j`/`k` move, `n` jumps to the next unreviewed article.
  - Export them to CSV, and import that CSV to restore them.
- For localhost access, `.claude/launch.json` defines a `reviewer` static server (port 8765).

## Reproduction repositories

Each confirmed case is written up as its own git repository (published values, replay
scripts, checks, write-up), which does not depend on `rngdetect`.
- **Location:** inside the case's paper folder, named after the case:
  `<project>/<doi slug>/<Journal>-<year>-<PMCID>-<doi slug>-<topic>/`.
- **GitHub:** each is pushed as a **private** repository to the
  [Metascience-Observatory-Reproductions](https://github.com/Metascience-Observatory-Reproductions)
  organisation. A case is made public only once its report has gone out.

## Replay kits

Every exported paper folder gets `forensic_review_rng/replay/`, which is runnable code that
regenerates each matched value. It is written by `rngdetect.report.replay_kit` from the screen's
own fits and checked when written. The kit contains:
- `published_values.csv`: every matched value with its table cell or spreadsheet cell, the
  printed cell text, and its rounding tolerance.
- `replay.py`: plain NumPy and Python `random`, with no `rngdetect` import. It has one section per block: seed, stream
  positions, and the roundest parameters that still reproduce every value (`750 + 1500 * u`, not
  `749.999…`). The parameters come from the screen's fit, or from a minimax fit when the fit
  misses by a hair. It writes `compare.csv` (published, generated, diff) and exits non-zero unless
  every claimed value is within half its printed rounding step. Values within one unit of the last
  printed digit are counted separately.
- `replay.R` for R streams, and `replay.m` with an MT19937 state file
  (`mt19937_seed<S>_state.txt`) for streams MATLAB's `rng(seed); rand` emits identically (it also
  runs in Octave).
- `README.md`: the blocks, the calls and the outcome of the check.

`published_values.csv` also has `rule` (the printed value is the generated one rounded, floored
or ceiled), `claimed`, `fit_tolerance` and `note`. Besides "reproduced" and "within one unit of
the last printed digit" there is a third status, "within the screen's fit tolerance".

The export runs each replay and checks that the emitted code computes exactly what the
detector's stream definitions give. A kit counts as reproduced only when every script exits 0 and
reports all claimed values reproduced (`replay.m` always exits 0, so its counts are compared). It records the outcome in each finding as
`computed.replay_kit`, and adds `a`, `b`, `replay_params` and `tolerance` to every listed block.
Existing folders are filled in without a re-export:

    PYTHONPATH=../forensic-metascience-ai-toolkit/src:. python -m rngdetect.cli replay-kits PROJECT \
        --europepmc runs/europepmc_tables_v2 --pmc-sheets SHEETS_RUN [SHEETS_RUN ...]

A kit is a starting point for a reproduction repo, not one. It reseeds for every block and does
not look for derived columns, neighbouring blocks or other tables. Its published values are as
the screen parsed them, so check them against `cell_text`.

## Viewing findings in the workbench

`rngdetect export-workbench` turns a screening run into findings-v2 runs the
forensic-metascience workbench reads (toolkit >= 1.101.0, which added producer
and run kind `rng_track`). Each screened paper gets
`<paper>/forensic_review_rng/findings.v2.json` and `run_meta.json`; with
`--push` the runs go to the local findings database, and the webapp shows them
after its next sync (30 s while active, 5 min idle).

```bash
TK=../forensic-metascience-ai-toolkit
PYTHONPATH=$TK/src:. <toolkit python> -m rngdetect.cli \
    export-workbench runs/my_screen <papers>/my_project --only-known-papers --push
```

- The run is a *component* run: shown beside the paper's review, never chosen as
  the review (latest run, verdict, numeric channel, worst severity).
- One finding per (file, page, generator, seed); its `computed.blocks` lists every
  matched block and `computed.replay` outlines the generating calls (one call per block, with
  comments for draws consumed before it and for a negative scale). The replay kit is the code
  that regenerates the values exactly.
- Every row is quarantined (severity 3 for tier 1, 2 for tier 2) with the reason
  stated: a match shows the values are seeded-generator output, not that the paper
  misrepresents them, and precision on real papers is not yet measured.
- A screened paper with nothing testable is filed with channel state `refused`
  ("nothing testable"), never as a clean result; a failed screen is `unknown`.
- `--only-known-papers` exports only papers the database already holds for that
  project, so a corpus screen does not add hundreds of papers that carry nothing
  but an RNG run. Without it, every screened paper is exported.
- `--only-with-findings` writes and pushes a run only for papers that have a finding.
- `--dry-run` builds and validates every document against the toolkit's schema and
  producer rules and writes nothing. A summary is written beside the run directory
  (`<run>.workbench_export.json`), including files outside any paper folder.

### Europe PMC, spreadsheet and PDF hits

`export-workbench --europepmc RUN PROJECT` takes a `rngdetect europepmc` table run instead of a
`screen` run. For each article with a hit (or each PMCID in `--pmcids`) it creates the paper
folder (article XML, `metadata.json`, provenance) from the corpus shards and writes its rng run.
- `--pmc-sheets SHEETS_RUN [...]` adds the spreadsheet hits of those runs to the same papers: the
  file is copied to `<paper>/supplementary/` and rows are anchored by cell.
- `--file-runs FILESET_RUN [...]` does the same for `fileset` runs over archive members.
- `--pmc-pdfs PDFS_RUN [...]` adds PDF figure hits: each article with a tier 1-2 hit gets its
  screened PDF in the paper folder and findings anchored by page and box. `--no-table-hits`
  leaves the table run's own hits out (a project of PDF findings only).
- `--verdicts CSV` imports the HTML reviewer's verdicts as run-scoped reviews; `--triage CSV` adds
  each paper's triage verdict to its rows' notes; `--corpus` and `--jobs` set the shard folder and the
  number of shard readers.
- A paper that was moved into a group folder of the project (`likely_innocent/<slug>`) is updated
  where it is, and is still pushed under the project's name.
- Needs the toolkit and `jsonschema` importable. `review-tables` needs neither.

`scripts/auto_export.py` follows running spreadsheet, file-set and PDF screens (`--file-runs`,
`--pdf-runs`; `--merge-into` adds PDF hits to a folder the main project already holds) and exports each newly positive
article this way. An article whose export fails is logged, recorded in the state file under
`failed` and retried when its hits change; the others are still exported.

## Scripts

All in `scripts/`; each has its usage in its docstring.

| script | purpose |
|---|---|
| `matlab_export_randn.m`, `stata_export.do` (zipped for a Stata user by `make_stata_package.py`), `spss_export_streams.sps` (written by `make_spss_export.py`) | one-off stream exports run inside MATLAB, Stata and SPSS. The Stata export also records checks of `runiform()`, `runiformint()`, other distributions, `drawnorm`, `sample` and `mt64s`, read by `rngdetect stata-check`; the SPSS files are read by `generators/spss.py` |
| `set_prepare.py`, `set_report.py` | prepare and report an author-set screen (`fileset`) |
| `pmc_sheets_batch_sample.py`, `pmc_sheets_ready.py` | pick and list articles for the spreadsheet screen |
| `auto_export.py`, `fetch_pmc_pdfs.py` | follow a screen into the review project; fetch article PDFs from the PMC Open Access bucket |
| `triage_extract.py`, `check_repo.py`, `backfill_repo_kits.py`, `run_repo_agents.py` | reproduction repos: triage context, the QA gate, copying replay kits into existing repos, and the driver that runs the triage and repo agents (`reproduction_repo_rollout.md`, `prompts/`) |
| `backfill_overlays.py`, `make_notebooks.py` | add to existing reproduction repos: overlay figures for PDF figure findings, and a Colab walkthrough notebook |
| `reuse_*.py`, `run_reuse_agents.py` | the data-reuse scan ([corpus_runs.md](corpus_runs.md#data-reuse-across-papers)) |
| `jitter_eval.py` | measures the plot-jitter rules against papers already triaged |
| `fix_recipes.py`, `fix_repo_identity.py`, `add_important.py` | one-off repairs across the reproduction repos: complete Finding programs, commit identity, the Important section |
| `check_commit_emails.py`, `check_machine_names.py` (with `.githooks/`) | preventive commit/push guards against personal or hostname-derived emails, machine hostnames and personal home paths; enable with `git config core.hooksPath .githooks` (wired automatically into repos created by `redo_repos.py`) |
| `author_overlap.py`, `site_candidates.py` | reports over a project's paper folders: shared authors, and candidates for the public findings site |
| `build_testset.py`, `fetch_nature_oa.py`, `check_fetched.py`, `screen_testset_guarded.sh` | the 2,000-paper test set (`MATCHERS`, `OUTROOT` select a pass) |
| `mem_watchdog.sh` | stops screening units when memory runs low |
