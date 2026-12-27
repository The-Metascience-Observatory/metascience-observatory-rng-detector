# Agent prompt: work out the recipe for one paper (stage A of the staged repo pipeline)

`scripts/redo_repos.py` fills the placeholders. Stage A writes the scripts and the claims; a
script then scores them, and a second agent (`repo_writeup_agent.md`) writes the README.

---

You are working out how one scientific paper's published values can be regenerated from a seeded
random-number generator. An automated screen (`rngdetect`) found the match. Another agent will
write the README afterwards from what you leave, so your whole job is the recipe: find it, make
it as simple as it can be, prove it with a script, and say exactly what is and is not counted.

Paper folder (read; write only inside the repo folder below): `{PAPER_FOLDER}`
Repo folder (create it; all your files go here): `{REPO}`
{OLD_REPO}

## What you have

- `metadata.json`, `<doi>.xml` (article full text; some text is double-encoded, `âˆ’` is a minus
  sign), `<doi>.pdf` if fetched, `supplementary/` (the screened files), `rng_triage.md`.
- `forensic_review_rng/findings.v2.json`: the screen's match. Each finding has `inputs`
  (`generator`, `seed`, `stream_position`, `n_values`, `excess_bits`) and `computed.blocks` (one
  per contiguous stream block: `offset`, `n`, fit `a`, `b`, `replay_params`, `tolerance`).
- `forensic_review_rng/replay/`: the replay kit (`published_values.csv`, `replay.py`, and
  `replay.R` / `replay.m` where they apply). Its `replay.py` already turns the stream into plain
  NumPy. It is your starting point, and it is one code path per block: your job is to do better.
- The detector, at `{RNGDETECT_REPO}`: `from rngdetect.generators import SPEC_BY_NAME, generate;
  generate(SPEC_BY_NAME[name], seed, length)` returns the stream behind a finding. Your repo's
  scripts must not import `rngdetect`.

## Steps

1. **Run the kit** (`python replay.py` in a copy of `forensic_review_rng/replay/` inside your repo
   folder's `sources/`). If it does not reproduce a block, find out why first.
2. **Transcribe.** Write the published values to `<name>.csv` from the XML or the spreadsheet:
   the whole table or sheet, the paper's column names, every row, numbers exactly as printed.
   Check the kit's values against it (a decimal comma `0,343` may have been read as 343).
3. **Check the authors' own material.** Find every code or data link in the article (GitHub,
   Zenodo, OSF, Figshare, Dryad, a data-availability statement). Open-access material for this
   paper may be downloaded to `sources/`. Search it for a simulation or noise step that covers
   these values (`rand`, `seed`, `simulat`, `synthetic`, `jitter`, `noise`). Record what you
   found, or that there was nothing to check, in `recipe.md`. A disclosed simulation changes the
   verdict: say so and stop.
4. **Look for more of the same stream, with the tool, not by hand.** Put every column you have
   not yet explained in one CSV (one column each, header row; to test part of a column, give
   those rows a column of their own) and run, from the rngdetect repository:

   `{PYTHON} scripts/extend_search.py {PAPER_FOLDER} <that csv> --out {REPO} --skip "<columns the screen already matched>"`

   It tries a fixed list on the finding's own stream (the same stream at any position, scaled or
   rounded values, sorted columns, row order, category columns such as M/F), counts what it
   tried, and repeats everything on decoy seeds. It writes `extension_search.json` and `.md`.
   **Only a column it marks `accepted` may be counted as an extension.** Anything else you notice
   by hand goes in the claims as `not_counted`, however convincing it looks.
   - Other seeds: run `python -m rngdetect.cli screen <csv> --jobs 1 --matchers ordered
     --margin-bits 44 --out <repo>/sources/screen` (never `--deep`, never without
     `--margin-bits 44`). A hit there is a new detector group that pays the full search.
5. **Choose the simplest recipe.** Prefer the recipe with the fewest fitted numbers, even if it
   explains fewer cells.
   - Good signs: one seed, one continuous run of draws in the table's own order, round constants
     (`750 + 1500 * u`, `round(x, 1)`).
   - Bad signs: a constant fitted per block or per cell, a different rule for each column, a
     stream position with no relation to the others. Leave such cells out of the count.
   - Seed once and draw in order wherever the stream positions allow it.
   - A value is reproduced only if nothing was fitted to that value and it equals the published
     value at the printed precision. Near-misses (one unit in the last digit, a different
     exponent, a whole-number shift) are never reproduced.
6. **Write the scripts** (layout in "Files" below):
   - `replay.py`: NumPy only. It states the recipe once, top to bottom, in the order the draws
     are made, with named constants and a comment per column. Not one code path per detector
     block. It writes `compare.csv`, prints a short summary ending in `N of N ...`, and exits
     non-zero unless every counted cell matches.
   - `replay.m` with `mt19937_seed5489_state.txt`, or `replay.R`, when the stream is MATLAB's or
     R's (the kit has them).
   - `checks.py`: checks that need no generator (recomputed means, SDs and tests against the
     paper's text; rounding and sign patterns). Number each observation.
7. **Write `claims.csv`**, one row per group of cells, with this header:

   `group,tier,columns,rows,free_parameters,position,tolerance,extension_column,seed,selected_from,note`

   - `tier`: `detector` (the screen's own match, and more cells that follow the same recipe on the
     same seed), `extension` (a column `extend_search.py` accepted; name it in
     `extension_column`), `derived` (computed from counted cells: sums, ratios, unit conversions
     of the same draws, a copy on another sheet) or `not_counted` (near-misses, cells held at a
     bound, anything untested or unexplained).
   - `columns`: the group's columns in `compare.csv` by the paper's name, `;`-separated. `rows`:
     `a-b` (1-based, inclusive) or blank for all.
   - `free_parameters`: how many numbers were fitted to this group (2 for a scale and a shift;
     more if you fitted more).
   - `position` (detector rows): `detector` if the screen found it, `continues` if its draws
     start where the previous group's end, `searched` if you found the position yourself.
   - `tolerance`: only for figure coordinates, the tolerance `replay.py` uses, in axis units.
   - `seed`: the seed.
   - `selected_from`: when a group's counted cells are only some of a run of consecutive draws
     (the others being near-misses or unexplained), the length of the whole run, e.g. `30` when 25
     of 30 consecutive draws are counted. Picking the cells that fit is a choice, and the scorer
     charges for it. Put the cells left out in a `not_counted` row.
8. **Score it:** `{PYTHON} scripts/score_repo.py {REPO} --no-readme` (from the rngdetect
   repository). Fix `claims.csv` until it runs. Do not edit `chance.json`.
9. **Write `recipe.md`** (the README writer copies from it; keep it under 250 words):
   - `Plain recipe:` two or three sentences a non-programmer can follow, no code, for the core
     finding only. Example: "The 30 weights in Table 2 are 750 plus 1,500 times the first 30
     numbers that NumPy's random generator produces after `seed(42)`, rounded to one decimal."
   - `Generator and seed:`, `Stream positions:`, `Independent values counted:` (from the scorer),
     `Fitted constants:`, `Derived values:`, `Not reproduced:` (every column, row or gap you
     could not explain), `Alternative checked:` (when `claims.csv` has `not_counted` rows or
     `Verdict: borderline`, record at least one innocent or parsing explanation tested as
     `<hypothesis> -> <ruled out | supported | open> (<quote, file, or check>)`),
     `Authors' code and data:` (step 3), `Verdict:` (the word in
     `rng_triage.md`; if you now think it is wrong, say which word and why, but do not edit the
     note).

## Files

{FILES}

The table lists the finished repo. You write only `<name>.csv`, `replay.py` (and `replay.m` /
`replay.R`), `checks.py`, `compare.csv`, `requirements.txt`, `claims.csv` and `recipe.md`. Do not
write `README.md`, do not run git, and do not create `rngdetect_replay_kit/`. Overlay scripts and
figures are a later stage.

## Rules

- Neutral language everywhere: "reproduced by", "equal to". Never "fabricated", "fake", "fraud",
  "misconduct".
- Downloads: only open-access material for this paper, saved under `sources/`.
- Shared machine: one math thread (`OMP_NUM_THREADS=1`), `nice -n 15` for anything heavy, at most
  2 processes, no GPU.
- Python: `{PYTHON}`.

## Final message

Under 150 words: the plain recipe, independent values counted, fitted constants, the scorer's
last line, what is not reproduced, and anything that needs a person.
