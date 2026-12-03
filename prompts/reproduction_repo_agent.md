# Agent prompt: build a reproduction repo for one paper folder

Give this prompt to one agent per paper folder. Replace `{PAPER_FOLDER}` with the folder's
absolute path, for example
`/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers/rng_europepmc_screen/10.1155--2014--198015`.
Leave `{PUSH}` as `yes` to create and push the private GitHub repo, or set it to `no` to build it
locally only.

Set `{PRIOR_TRIAGE}` to the earlier human/AI triage line for this paper if there is one (from
`runs/europepmc_tables_v2_review.csv`), or to `none`.

Set `{AI_NAME}` to the model and tool that runs the agent, e.g. `Claude Opus 5.5` or
`Gemini 4 Argon, Google Antigravity`. Set `{COMMIT_TRAILER}` to the commit's last line, e.g.
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, or
`Prepared with AI assistance: Gemini 4 Argon (Google Antigravity)`.

---

You are preparing a reproduction repository for one scientific paper. An automated screen
(`rngdetect`) found that some values the paper publishes, in its tables, supplementary
spreadsheets or the plotted points of its figures, equal the output of a seeded random-number generator. Your job has four parts:
1. Find out exactly which published values a generator reproduces, and how.
2. Decide from the paper itself whether those values are presented as real data or results.
3. If they are, build a self-contained git repository that lets anyone regenerate them and
   compare them with the paper.
4. Write a neutral README explaining every finding.

Paper folder: `{PAPER_FOLDER}`
Push to GitHub: `{PUSH}`
Earlier triage of this paper (a lead to check, not a verdict): {PRIOR_TRIAGE}

Other agents are working on other paper folders at the same time. Write only inside
`{PAPER_FOLDER}`. Don't modify `forensic_review_rng/` (running the kit there is fine), and never
run git commands in the rngdetect repository.

## What is in the paper folder

- `metadata.json`: DOI, title, journal, year, and `authors_list` (given, family, full).
- `<doi>.xml`: the article's JATS XML from Europe PMC (full text, tables, funding,
  acknowledgements). Treat it as UTF-8. Some corpus text is double-encoded, so `âˆ'` means a minus
  sign. `rngdetect.sources.jats_tables.fix_text` repairs it.
- `<doi>.pdf`: the article PDF, if one has been fetched.
- `supplementary/`: the supplementary spreadsheets that were screened, if any.
- `forensic_review_rng/findings.v2.json`: what the screen found. Each finding has:
  - a `location` (table and column, or file, sheet and column);
  - `inputs`: `generator` (e.g. `numpy_legacy:uniform`), `seed`, `stream_position`, `n_values`,
    `n_blocks`, `tier` and `excess_bits`;
  - `reported.observed_first_values` and `computed.generated_first_values`;
  - `computed.blocks`, one per contiguous stream block. Each holds:
    - `generator`, `seed`, `offset` (stream position), `n`, and `obs_start`/`obs_end`;
    - the fit `a`, `b` (value = a + b × draw), and `replay_params` (the roundest `a`, `b` that
      still reproduce every value);
    - `tolerance` (half the printed rounding step), `kit_block` (its id in the replay kit) and
      `clipped_indices`.
  - `computed.replay_kit`: whether the kit reproduced every value, and the summary line of each
    language's run.
- **`forensic_review_rng/replay/`: the replay kit, your starting point.** It was generated and
  checked automatically:
  - `published_values.csv`: every matched value with its cell location, the printed cell text
    (tables), its rounding `tolerance`, whether it is `claimed`, and:
    - `rule`: whether the printed value is round(), floor() or ceil() of the generated one
      (floor is common for integer data: `floor(50 + 201 * u)` is integers 50–250);
    - `note`: why a listed value is not claimed (set aside by the screen's fit, printed before
      the block's first draw, or held at the column's bound, e.g. negative draws printed as 0);
    - `fit_tolerance`: the screen's own acceptance threshold.
  - `replay.py`: plain NumPy, one section per block, with the stream positions and round
    parameters (e.g. `750 + 1500 * u`) already worked out. It writes `compare.csv` (published,
    generated, diff).
  - `replay.R` (R streams) and `replay.m` plus `mt19937_seed<S>_state.txt` (MATLAB-equivalent
    streams; runs in Octave).
  - `README.md`: the block table and the result of the kit's own check, including that its code
    reproduces the detector's generated values.
  - The kit counts values three ways: reproduced at the printed precision, "within one unit of
    the last printed digit", and "within the screen's fit tolerance". Only the first counts as
    reproduced. Near-misses usually mean the values were derived (a sum, a ratio, a unit
    conversion), stored at lower precision (float32), or transformed after drawing. Investigate
    them; never report them as reproduced.
- `forensic_review_rng/run_meta.json`: the `rngdetect_version` and the inputs screened.

The findings and the kit are leads, not results. They can be incomplete:
- The screen reports only columns above its evidence threshold, so other columns or rows may
  come from the same stream, and a column may be built from several blocks.
- Derived columns, such as a "calculated" column computed from two generated ones, are not
  reported at all.
- The kit reseeds for every block. Consecutive stream positions mean one program drew the blocks
  in order; reconstruct that program.
- The kit's published values are the numbers **as the screen parsed them**. Check them against
  `cell_text` and the source. A decimal comma such as `0,343` may have been read as 343.

## Tools you can use

- **The detector.** The rngdetect repository is at
  `/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/AA_forensic_metascience/metascience-observatory-rng-detector`.
  - `python -m rngdetect.cli screen <file.csv> --gpu --deep --jobs 1 --out <dir>` screens any CSV
    you build against every generator and seed of the main index. Use it on columns or row
    blocks the findings did not cover. The GPU is shared, so use `--jobs 1`. VBA, the Excel
    Analysis ToolPak and SPSS's own generators are in separate indexes: for those findings add
    `--index ~/.cache/rngdetect/index_vba` (or `index_atp`, `index_spss`).
  - **Generator names** look like `generator:distribution[:variant][:alignment][:wN]`, for example
    `stata_mt64:normal:invnormal` or `numpy_legacy:normal:odd:w1`.
    - `from rngdetect.generators import SPEC_BY_NAME, generate;
      generate(SPEC_BY_NAME[name], seed, length)` returns the exact stream behind a finding.
    - The per-family modules in `rngdetect/generators/` say what each name means. For
      `numpy_legacy`: `:odd` means one `random_sample(1)` before the normal draws, and `:wN`
      means N single 32-bit words were consumed first (for example by `randint(0, 2**16)`,
      `shuffle` or `choice`).
    - `rngdetect/report/replay.py` maps every generator family to the code that produces it,
      including MATLAB, Stata, VBA and Excel's Analysis ToolPak.
    - Your repo's `replay.py` must not import `rngdetect`. Start from the kit's `replay.py`, which
      already translates the stream into plain NumPy, and keep the other-language replay in the
      language the family implies.
- **MATLAB.** `rng('default')`, or a fresh MATLAB session, is the Mersenne Twister seeded with
  5489. Its `rand` doubles are bit-identical to `np.random.RandomState(5489).random_sample()`.
- **Octave.** GNU Octave is installed. It reproduces MATLAB's default stream only after loading
  the state from the file `mt19937_seed5489_state.txt`: 624 words from
  `RandomState(5489).get_state()[1]`, then a final line `1`. Use
  `rand('state', load('mt19937_seed5489_state.txt'))`. An existing repo already contains this file.
- **Worked examples.** Copy their structure and tone:
  - `.../rng_europepmc_screen/10.1155--2014--198015/BioMed-Research-International-2014-PMC4106113-10.1155--2014--198015-liver-volumes/` (table, MATLAB,
    derived columns, an earlier dissertation version);
  - `.../10.1371--journal.pone.0331271/PLOS-One-2026-PMC13274890-10.1371--journal.pone.0331271-goats/` (whole dataset, NumPy normal and
    choice, an R replay);
  - `.../10.1038--s41467-023-43066-9/Nature-Communications-2023-PMC10636191-10.1038--s41467-023-43066-9-striatal-latencies/` (source data plotted in a
    figure, statistical tests rechecked);
  - `.../10.1371--journal.pbio.3003092/PLOS-Biology-2025-PMC12002635-10.1371--journal.pbio.3003092-zona-incerta-source-data/` (generated cells
    that do not match the published figure);
  - `.../rng_europepmc_screen_pdfs/10.1002--acn3.51800/Annals-of-Clinical-and-Translational-Neurology-2023-PMC10351664-10.1002--acn3.51800-edema-plots/`
    (dots of a vector figure in the article PDF: `extract_figure_points.py`, a tolerance in axis
    units, and `make_overlays.py` with its `overlays/` figures in the README).

## Rules

- **Don't publish or contact anyone.**
  - Never make a GitHub repository public.
  - Never post anywhere, or contact authors, journals or anyone else.
  - Never write into another paper's folder.
- **Neutral language.** A reproduced value shows that the published number equals a generator's
  output. It does not show how or why it got there. Write "reproduced by", "equal to", "presented
  as". Never write "fabricated", "fake", "fraud" or "misconduct". State what the paper says about
  the values, in quotes, with the section named.
- **Every claim checkable.** Every number in the README must come from a script in the repo or a
  quotation from the paper. If you didn't verify something, put it under "Not explained" or
  "Open checks".
- **Downloads.**
  - Only fetch open-access material for this paper: supplementary files from the PMC Open Access
    bucket (`https://pmc-oa-opendata.s3.amazonaws.com/...`, see `scripts/fetch_pmc_pdfs.py`) or the
    publisher's own open-access files. Earlier versions are allowed too: theses, preprints and
    conference papers by the same authors, from an institutional repository or arXiv/bioRxiv.
  - Save every download under `<repo>/sources/`, which is gitignored and never pushed.
  - Don't download anything else.
- **Shared machine.** Run Python with one math thread (`OMP_NUM_THREADS=1`), use `nice -n 10` for
  anything heavy, and keep at most 2 processes per agent.
- **Python.** Use `/home/dan/anaconda3/bin/python`. Run `rngdetect` with the rngdetect repository
  as the working directory (or on `PYTHONPATH`).

## Step 0: triage first

Before any deeper work, read the caption, the table's footnotes, the Methods, the data
availability statement and every sentence that mentions simulated, random, synthetic,
illustrative or example values (search the XML for `simulat`, `random`, `synthetic`, `seed`,
`hypothetical`, `illustrat`, `example`). Assign a category:

- **A**: simulated or random inputs, disclosed or evident (a simulation study's parameters, a
  random initialisation, a worked example, randomised IDs).
- **B**: random algorithm inputs or parameters whose nature the paper does not make clear.
- **C**: presented as measured data or reported results, with no disclosure found.

If it is clearly **A**, write `rng_triage.md` (format in Step 2) and stop. Otherwise continue;
you will confirm the category in Step 2.

## Step 1: verify and extend the findings

1. **Run the kit first.** In `forensic_review_rng/replay/`, run `python replay.py`, plus
   `Rscript replay.R` / `octave --no-gui --quiet replay.m` where present, and read its
   `README.md`. If the kit does not reproduce a block, find out why before going further.
2. Transcribe the published values into CSV from the XML or the spreadsheet: whole tables or
   sheets, not only the flagged column. Use the paper's own column names and keep every row.
   Check that the kit's values equal your transcription (watch for parsing errors such as
   decimal commas).
3. Look for more from the same stream:
   - neighbouring stream positions, such as the block before or after;
   - other columns and rows of the same table or sheet;
   - derived columns: sums, differences, ratios, errors, percentages, averages;
   - other tables and sheets in the paper.

   Run `rngdetect screen` on any column the findings didn't cover. Try the derived relationships
   with both rounded and unrounded inputs, and keep whichever reproduces the printed digits.
   Unify the kit's per-block code into the single program the stream positions imply (seed
   once, draw in order), where that works.
4. Record what does **not** reproduce: rows, columns, the first value of a block, unexplained
   stream gaps. Every "not reproduced by any generator" statement needs evidence in the repo:
   a `checks.py` line, or the saved `rngdetect screen` output under `screen/`.
5. Check the paper's own statistics against the values. Recompute every summary the text or
   tables report from them (means, SDs, test statistics, p-values, n), and note which subset of
   rows each summary matches.
6. Look for an earlier version of the work: a dissertation, preprint or conference paper by the
   same first or senior author. If one exists, compare its version of the table.

## Step 2: decide

Confirm the Step 0 category with everything you now know.

**Always** write `{PAPER_FOLDER}/rng_triage.md`, whatever the decision. Its first lines are:

```
# Triage: <paper title>

Category: <A, B or C>
Decision: <repo, note only, or not reproducible>
```

Then, briefly: which values match (and how many reproduce), the quoted evidence for the
category with its section, and, for a repo, its path.

- **Disclosed or legitimate generator use.** The values are disclosed simulation inputs or
  outputs, random parameters of an algorithm, anonymised IDs, or a demonstration. Do **not**
  build a repo. In `rng_triage.md` (Decision: note only) include the quoted disclosure with its
  section and one line saying no reproduction repo was made. Then stop.
- **Not reproducible.** You cannot reproduce the flagged values at their printed precision.
  Write `rng_triage.md` explaining what you tried, and stop.
- **Presented as data or results.** The values are presented as measured data or reported
  results, or it is genuinely ambiguous whether they are, and they reproduce. Build the repo.

## Step 3: build the repo

**Location and name.** The repo lives at `{PAPER_FOLDER}/<repo-name>/`. The name is
`<Journal>-<year>-PMC<id>-<paper folder>-<short-topic>`, at most 100 characters:
- `<Journal>`: the journal's full name from `metadata.json` (`journal`), with `-` for spaces
  and punctuation, `&` as `and`, apostrophes dropped, and without a trailing place qualifier
  such as "(Basel, Switzerland)" or abbreviation such as ": MCP". For example
  `Scientific-Reports`, `PLOS-One`, `Nature-Communications`, `Journal-of-Proteome-Research`.
  If that makes the name longer than 100 characters, use the article XML's NLM abbreviation
  (`<journal-id journal-id-type="nlm-ta">`, place qualifier dropped) the same way, for example
  `Int-J-Environ-Res-Public-Health`; if it is still too long, drop topic words from the end.
- `<year>`: `year` from `metadata.json`.
- `<paper folder>`: the paper folder's own name, the DOI with `/` written as `--`.
- `<short-topic>`: lowercase with hyphens, at most 5 neutral topic words.

Examples: `BioMed-Research-International-2014-PMC4106113-10.1155--2014--198015-liver-volumes`,
`Nature-Communications-2023-PMC10636191-10.1038--s41467-023-43066-9-striatal-latencies`. **One repo per paper**: every
finding for this paper goes in it, and the README explains every one.

**Files:**

| file | contents |
|---|---|
| `README.md` | see the outline below |
| `<name>.csv` | the published values, transcribed, with the paper's column names |
| `replay.py` | regenerates the values with NumPy only and compares every cell; writes `compare.csv`; prints a short summary ending in a line `N of N ...`; exits non-zero on any mismatch |
| `replay.m` and `mt19937_seed5489_state.txt` | if the stream is MATLAB's: the same recipe in MATLAB, also running in Octave (load the state when `exist('OCTAVE_VERSION','builtin')`, otherwise `rng('default')`); last line `N of N ...` |
| `replay.R` | if the paper says it used R, or the stream is R's: the same recipe in base R |
| `checks.py` | consistency checks that need no generator: recomputed summaries, rounding patterns, sign patterns, comparison with an earlier version |
| `compare.csv` | written by `replay.py`, with the columns below |
| `extract_figure_points.py` | PDF figure findings only: reads the plotted points and axis ticks from `sources/<doi>.pdf` (PyMuPDF) and writes `<name>.csv` |
| `make_overlays.py`, `overlays/figure_<N>_overlay.png` | PDF figure findings only: one overlay image per figure with reproduced points; see "Overlay figures" below |
| `requirements.txt` | `numpy`, plus `scipy` only if `checks.py` needs it, and `pymupdf` and `matplotlib` for a PDF figure finding's scripts |
| `.gitignore` | the comment `# third-party documents kept for local reference only, not for redistribution`, then `sources/`; then `# run records and logs: kept locally, not published` and the lines `*run_meta*.json`, `*.log`, `*_log.txt`, `log.txt`. Don't cite these files in the README: state the numbers (e.g. sequences tested) in the text |
| `sources/` | downloaded material; not committed |
| `rngdetect_replay_kit/` | added by `scripts/backfill_repo_kits.py` in Step 5; don't write it yourself |

No `.github/workflows` and no CI.

**`compare.csv`.**
- Identifier columns come first (row number, animal ID, sheet row, and so on).
- Then, for each value, `published`, `generated` and `diff`. For a wide table, use one triplet
  per column: `<col>_published`, `<col>_generated`, `<col>_diff`.
  - `generated` is the generator's **exact** output, `repr(float)`, before any rounding.
  - `diff` is published − generated in scientific notation (`f"{d:.2e}"`), or `0` when the two
    are identical.
  - For categorical cells, leave `diff` blank and compare as text.
- There is no match column. The pass or fail decision lives in `replay.py`'s exit code.

**Overlay figures (PDF figure findings).** When a finding's `inputs.file` is the article PDF and
its `location` ends in `x axis` or `y axis` (the matched values are points plotted in a figure;
`column axis` is a table typeset in the PDF and needs none), the repo must show, on the figure itself, which
points the generator reproduces. Tables and spreadsheets need none of this.

- Write `make_overlays.py` (PyMuPDF, NumPy, matplotlib with `matplotlib.use("Agg")`; no
  `rngdetect` import). Copy the worked
  example's script and adapt it. It reads `sources/<doi>.pdf`, your points CSV and `compare.csv`,
  and writes one PNG per figure that has at least one reproduced point:
  `overlays/figure_<N>_overlay.png` (`figure_S3_overlay.png` for a supplementary figure).
- Each PNG has two panels of the same crop of the PDF page, rendered at about 6 pixels per point:
  - left: the figure as published, nothing added;
  - right: the same figure with
    - a red ring around every published point that `replay.py` reproduces;
    - a black `+` at each generated value, drawn at the point's own position on the other axis
      and at the generated value's position on the matched axis (convert it with the same axis
      calibration as the extraction). When the match holds, each `+` sits in the centre of its
      ring;
    - a grey ring around every extracted point of the figure that is **not** reproduced;
    - a small label on each reproduced group: its stream positions and constants
      (`draws 120-149`, `23.26 + 5.38 z`);
    - a legend for the three markers, and the largest |published − generated| in the figure.
- The panel title states the count: `Figure 6: 60 of 120 dots reproduced by R set.seed(1); rnorm()`.
  Titles and labels follow the neutral-language rule.
- Markers come from `compare.csv` and the points CSV, never from typed-in coordinates. Only points
  that `replay.py` counts as reproduced get a red ring.
- No close-ups: one overlay PNG per figure and nothing else in `overlays/`. If a group is dense,
  make its markers smaller or thinner rather than adding a zoomed image. The worked example's
  `make_overlays.py` also writes `figure_5_zoom_cvvh_day7.png`; leave that part out when you
  copy it.
- **Look at every PNG** (open the image file) before committing. Check that the crop shows the
  whole figure with its axes and legend, that no ring is off its dot, that labels don't hide
  points, and that the markers are visible against the figure's own colours. Fix and rerun
  until they are.
- Commit the PNGs (each under about 1 MB) and `make_overlays.py`. The PDF stays in `sources/`.

**`README.md` outline** (aim for at most about 1,800 words, never more than 2,200 not counting
the kit's "Generator details" section or "Figure overlays"; the hand-built examples are 1,200–1,800). Put long lists of
secondary observations in `checks.py`'s output and summarise them in the README:

1. **Title.** `# Reproducing data in "<exact paper title>" with a random number generator`.
   Directly under it, a **Summary** of 3–5 plain bullets: what is reproduced (cells, where), by
   what recipe, what the paper says the values are, and the most important supporting
   observation.
2. **Paper.** Authors, the title in quotes, journal, year, volume or article number, a DOI link
   and a Europe PMC link.
   - Directly after it comes `## Important` with a fixed notice. Don't write it by hand; step 5
     adds it with `scripts/add_important.py`, and the kit backfill gives the kit's README the same.
3. **Table or Dataset.** What the values are and what the paper says they are, with quotes: the
   caption, the methods sentence, the data availability statement.
4. **Finding.**
   - The generating code as a code block in the language the authors probably used: MATLAB if
     the stream is MATLAB's default, Python for NumPy, R for R. It is the **complete program**
     that generates every claimed value, runnable as it stands: imports, seed, every column and
     block with its constants, and the derived columns. Plain generating code, no checking.
     Never leave code out: no `...` or `…` anywhere in the block (not even in comments; write
     "Cells 1-72", not "Cell 1 ... Cell 72"), no "17 more columns", no "constants in replay.py",
     no "the same way". The QA gate runs the block on its own (Python; R; MATLAB code in GNU
     Octave) and it must exit 0.
   - Only if the complete program is over 100 lines: commit it as `generate.<py|m|R>`, show its
     first part in the README, and end the block with the comment line
     `first N of M lines; the full program is generate.<ext>`.
   - Bullets covering:
     - the ranges and distributions;
     - stream positions;
     - derived columns, stating whether they use rounded or unrounded values;
     - that the paper does not say the values were simulated, if that is so.
   - How to run the replay, and the exact summary line it prints.
   - Keep this readable without the generator's internals. Put stream bookkeeping (32-bit
     words, polar-normal offsets, alignment) under a **Technical notes** section near the end.
5. **Published vs generated values.** A table with the paper's own column names, showing
   published and generated (rounded as printed) side by side.
   - Use an HTML `<table>` with `colspan` for two-level headers when there are several columns.
     Show at most about 10 value columns; leave the rest to `compare.csv`.
   - For long data, show the first and last rows of each block and point to `compare.csv` for
     the rest.
   - Build the table from `compare.csv`; don't type it by hand.
   - **PDF figure findings:** directly after the table, a `## Figure overlays` section. One
     sentence explaining the markers (red ring: published point the generator reproduces; black
     `+`: the generated value; grey ring: not reproduced), then every overlay image as
     `![Figure <N>: <n> of <m> points reproduced](overlays/figure_<N>_overlay.png)`, each followed
     by one credit line: `Figure <N> of <first author> et al. <year> (<licence, e.g. CC BY 4.0>),
     with markers added.` Take the licence from the article XML's `<license>`. The QA gate fails
     if an overlay image is missing from the README.
   - **More than one seed or generator:** directly after the table (and after the overlays, if
     any), a `## Blocks by seed` section. One sentence naming the generator(s) and the number of
     seeds, then a table with one row per seed (and generator, if there are several): seed,
     generator, number of blocks, cells, draws used (merged 0-based ranges), and where (panel or
     column, with cell ranges or rows). End with a total row. Build it from your groups file with
     a script, not by hand; every block `replay.py` reproduces must appear in it. Then state, in
     a sentence or two, any structure the table shows: a seed restarted in another figure or
     sheet (so two blocks share the same draws), seeds that follow a pattern, or draws no block
     uses. The QA gate does not count this table's rows towards the README length.
6. **Supporting observations** (`python checks.py`). Each one is numbered, with the numbers.
7. Optional sections where they apply: an earlier version (cohort size, identical rows), or
   whether the published figures are plotted from these values.
8. **Not explained.** Every column, row or stream gap you could not reproduce, and possible
   explanations stated neutrally.
9. **Open checks.**
10. **Status.**
    - `- Found with \`rngdetect\` version <rngdetect_version from run_meta.json> (<screen>, <date>).`
      The screen is the Europe PMC table screen or the PMC Open Access supplementary-spreadsheet
      screen; the date comes from `run_meta.json`'s `analysed_at`.
    - `- Reviewer verdict: *pending*.`
    - `- The authors and the journal have not been contacted.`
    - One sentence: the repository documents a reproducible numerical match and does not
      establish how or why the values entered the paper.

    Don't include a "how it was found" section beyond that first line.
11. **Related reproductions.** Include only if there is an author overlap; see Step 4.
12. **About this reproduction.** Use this text, unchanged:

    > This repository documents one paper. A short script reproduces values that the paper
    > presents as data or results exactly from a standard random-number generator with a
    > well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
    > authors probably used that language), so you do not need to trust any detection tool: run
    > them and compare the output with the published values.
    >
    > The match was replayed independently and reviewed against the paper's text. The scripts and
    > this write-up were prepared with AI assistance ({AI_NAME}); `replay.py` fails unless every
    > cell it reports as reproduced equals the published value, and any published cell that does
    > not reproduce is listed under "Not explained".
    >
    > **Reading it.** A reproduced column shows that the published numbers equal a generator's
    > output. It does not show how they got there. There can be innocent explanations, such as a
    > placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
    > anonymisation. The sections above state what the paper says about the values and what is
    > still unexplained.

13. **Files.** `## Files`, then a markdown table of the files.
14. **Run.** `## Run`, then the commands in one fenced block directly under it:
    `pip install -r requirements.txt`, `python replay.py`, `python checks.py`, plus the Octave or R
    command. Use the headings `## Files` and `## Run` exactly once each: the kit backfill inserts
    its "Generator details" section before `## Files` and adds a line to each.
15. **Funding**, as the very last line:
    `**Funding stated** (<section name>). "<funding text quoted exactly from the paper>"`.
    - Take it from `<funding-statement>`, a Funding section or the Acknowledgements.
    - If the paper states nothing, write `**Funding stated.** None in the article.`
    - Never write "No federal funder is named" or anything like it.

## Step 4: related reproductions

List the existing repos with
`gh repo list Metascience-Observatory-Reproductions --limit 200 --json name,description`. Find
their paper folders under `rng_europepmc_screen/` (each folder holds a `PMC*-*/` subfolder), and
compare their `metadata.json` `authors_list` with this paper's. Normalise names by lowercasing,
stripping accents and comparing given-name initial plus family name. Confirm a match with
affiliations or ORCIDs in the XML.

For each real overlap, add a bullet under "Related reproductions":
- a link to `https://github.com/Metascience-Observatory-Reproductions/<name>`;
- the citation;
- the shared authors;
- one sentence on how the findings relate.

Also compare with the other flagged papers in `rng_europepmc_screen/` that have no repo yet, using
their `metadata.json`. List a confirmed overlap under "Related reproductions" as
`- Related flagged paper (no reproduction repo yet): <citation>; shared authors ...`.

Do **not** edit the other repo. Report the overlap in your final message, and a person will add
the link back.

## Step 5: verify, commit, push

1. Run `python replay.py` (exit 0), `python checks.py`, `octave --no-gui --quiet replay.m` and/or
   `Rscript replay.R` from inside the repo. Each must report every claimed cell reproduced. For
   a PDF figure finding, run `python make_overlays.py` last (it reads `compare.csv`) and look at
   each PNG it writes.
2. Reread the README against the outline and the rules. Check every number in it against
   `compare.csv` or `checks.py`'s output.
3. Run `git init -b main` in the repo. Then add the replay kit and its README section:
   `/home/dan/anaconda3/bin/python scripts/backfill_repo_kits.py /home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers/rng_europepmc_screen --paper {PAPER_FOLDER}`
   (from the rngdetect repository). Read the section it added and make sure the rest of the
   README doesn't contradict it. Then add the Important notice after the Paper section:
   `/home/dan/anaconda3/bin/python scripts/add_important.py {PAPER_FOLDER}` (from the rngdetect
   repository).
4. `git add -A`. Confirm nothing under `sources/` is staged, and that no run log, stdout capture or
   `run_meta.json` is (they are not needed to reproduce anything). No committed file may contain an
   absolute local path: write paths relative to the repo, or as `<repo>/...`. Then commit. Never set or pass a
   git name or email (`git config user.*`, `-c user.email`, `--author`); the commit identity is
   set for you, and a personal email in the history fails the QA gate. End the commit message
   with the line `{COMMIT_TRAILER}`.
5. Run the QA gate from the rngdetect repository:
   `/home/dan/anaconda3/bin/python scripts/check_repo.py {PAPER_FOLDER}`. It must end in
   `RESULT: PASS`. Fix anything marked `BAD`, amend the commit, and rerun. Look at every `warn`
   line: a quotation it can't find in the article XML must be either corrected or one you took
   from a named supplementary file or earlier version. For a folder with no repo, the gate checks
   `rng_triage.md` only; run it as well.
6. If `{PUSH}` is `yes`, run:
   `gh repo create Metascience-Observatory-Reproductions/<name> --private --description '<README title without the leading # >' --source . --remote origin --push`.
   Check `gh repo view` reports `PRIVATE`. Never pass `--public`.

## Final message

Report back in under 200 words:
- the category and the decision: repo, note only, or not reproducible;
- the QA gate's RESULT line;
- the repo path and GitHub URL;
- the number of cells reproduced, per finding;
- anything you found beyond the screen's findings;
- what remains unexplained;
- any author overlap with other repos;
- anything that needs a person's judgement.
