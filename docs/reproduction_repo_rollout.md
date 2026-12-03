# Plan: reproduction repos for the remaining rng_europepmc_screen papers

Draft, 2026-11-12. The sections below are the plan as first written; this status block was added
on 2026-11-13.

## Status on 2026-11-13

- **Counts** (a snapshot; the project is still being added to): `rng_europepmc_screen/` holds
  396 paper folders with `findings.v2.json`, 291 with an `rng_triage.md`, and 175 reproduction
  repos. Some papers sit one level down in `likely_innocent/`.
- **Done from Stage 0:**
  - the prompt changes of item 1 are in `prompts/reproduction_repo_agent.md`;
  - `scripts/check_repo.py` exists (item 2; what it checks is listed there as it now is);
  - `scripts/triage_extract.py` and `prompts/triage_agent.md` cover the triage-only pass of Stage 1.
- **Not written:** the driver `scripts/run_repo_agents.py` (item 3) and its `runs/repo_queue.csv`
  and `runs/repo_rollout.csv`. Agents have been started by hand.
- The "Where things stand" numbers below (191 folders, 9 repos) are those of 2026-11-12.

## Where things stand

`rng_europepmc_screen/` has **191 paper folders**. Each has `findings.v2.json` and a checked replay
kit (`forensic_review_rng/replay/`). **9 have a reproduction repo**: 4 on GitHub, plus 5 local repos
from the Gemini pilot. That leaves **182** to go:

| source | triage so far | folders without a repo |
|---|---|---|
| table screen (Europe PMC) | A: disclosed or evident simulation | 27 |
| table screen | B: ambiguous (random algorithm inputs, not clearly disclosed) | 13 |
| table screen | C: presented as measured data or results | 57 |
| spreadsheet screens (PMC supplementary, VBA) | **not triaged** | 85 |

A repo is worth making only where generated values are presented as data or results (C, and B
when the agent cannot rule it out). Category A papers get a short triage note instead. So the
first job is a triage decision for every folder; the expected number of repos is roughly
**100–130**, not 182.

**What we have:**
- the agent prompt (`prompts/reproduction_repo_agent.md`), with the pilot fixes;
- the kits;
- the pilot's checker, now `scripts/check_repo.py`; its independent-check script is still scratch;
- the backfill script (`scripts/backfill_repo_kits.py`).

**What is missing:**
- an unattended driver;
- triage for the spreadsheet papers;
- author data for the spreadsheet papers.

## Stage 0: tooling (me, about half a day)

1. **Prompt update** (`prompts/reproduction_repo_agent.md`):
   - Repos must include `rngdetect_replay_kit/` and the "Generator details" section. Run
     `scripts/backfill_repo_kits.py` as the last build step, not by hand.
   - Explain the kit's new statuses: `rule` (round/floor/ceil), values held at a column bound,
     and "within the screen's fit tolerance". Agents should investigate the near-misses and the
     within-fit values (a derived formula? float32 storage?), not report them as reproduced.
   - Mandatory triage first: write `rng_triage.md` with a category and the quoted disclosure for
     every folder, repo or not.
   - Flagged papers that share authors but have no repo yet are listed as "Related flagged paper
     (no reproduction repo yet)" in the README; Stage 5 turns them into links.
2. **`scripts/check_repo.py PAPER_FOLDER [--no-run]`**, the QA gate, promoted from the pilot's
   `review_repo.py`. It prints `RESULT: PASS` and exits 0 only when all of these hold:
   - **Triage note:** `rng_triage.md` exists and states `Category: A/B/C` and `Decision: repo /
     note only / not reproducible / pending`; at most one repo, and one exists exactly when the
     decision is `repo` (`pending` allows either).
   - **Repo name:** `<Journal>-<year>-PMC<id>-<paper folder>-<up to 5 words>`, at most 100
     characters.
   - **PDF figure findings** (added 2026-11-20; a finding whose `inputs.file` is the article PDF and whose location is an `x axis` or `y axis`):
     `make_overlays.py` and `overlays/figure_<N>_overlay.png` are committed, and the README shows
     every overlay image. The repo agent draws them (prompt, "Overlay figures"). Repos built
     before this date have none and fail these checks until they are backfilled.
   - **README layout:** title format, summary bullets, the rngdetect version line, no "how it was
     found" section, the funding statement as the last line with no "federal funder" wording, the
     AI-assistance sentence, none of the words fabricated, fraud, fake or misconduct.
   - **Length:** README over 2,200 words fails (a warning from 2,000; the target is about 1,800).
     The kit section is not counted.
   - **Kit:** the `rngdetect_replay_kit/` folder and its README section are present.
   - **Data files:** `compare.csv` has published, generated and diff columns and no match column;
     `sources/` is in `.gitignore` and untracked.
   - **Git:** `README.md`, `replay.py`, `compare.csv`, `requirements.txt` and `.gitignore` are
     committed, the working tree is clean, a commit trailer is present, any remote is the
     reproductions organisation, and there is no `.github/`.
   - **Code:** no script imports `rngdetect`; unless `--no-run`, `replay.py`, `checks.py`,
     `replay.m` and `replay.R` exit 0.

   Warnings only, which do not change the exit code:
   - a quotation of 30 or more characters that is not found in the article XML (supplementary
     files are not searched);
   - a markdown table wider than 12 columns.

   Reported for information: the result of running the kit's own `replay.py`. The GitHub "About"
   text is not checked. The replays rewrite `compare.csv`; the gate puts tracked files back
   afterwards, and only in a working tree that was clean before.
3. **`scripts/run_repo_agents.py`**, the driver:
   - reads a queue CSV and runs N agents in parallel (default 4) at nice 10 with
     `OMP_NUM_THREADS=1`;
   - 45-minute timeout per paper, with a log per paper;
   - resumable: skips folders that already have a repo or `rng_triage.md`;
   - after each paper it runs `check_repo.py` and records the outcome in `runs/repo_rollout.csv`
     (paper, category, decision, minutes, checker, verifier, pushed);
   - a paper that fails the checker is re-queued once, with the checker output appended to the
     prompt; a second failure goes to the human queue.
4. **Author table for all 191 papers.** Extend `runs/europepmc_tables_v2_authors.csv` (tables
   only) with the same OpenAlex and name-normalisation scripts, so overlaps are computed, not left
   to each agent.

## Stage 1: triage all 182 (cheap)

- A short triage-only prompt per folder. It reads:
  - the kit README;
  - the caption and footnotes;
  - the Methods;
  - the data availability statement;
  - every sentence mentioning simulated, random, synthetic or illustrative values.
- It writes `rng_triage.md`: category A/B/C, the quoted evidence with its section, and a
  decision (repo or note only).
- About 2–5 minutes per paper on a cheaper model, so about 3–4 hours of wall clock at 4 in
  parallel.
- **Output:** `runs/repo_queue.csv`.
- **Your step (about 15 minutes):** skim the A list, and any table paper whose category changed
  from the earlier review, before Stage 3.

## Stage 2: second pilot, 10 papers

Pick papers that test what the first pilot didn't:
- 3 category C tables;
- 3 spreadsheet papers;
- 2 category B;
- 1 category A, to exercise the triage gate;
- 1 paper whose kit does not fully reproduce (for example `j.cirep.2025.200257`), to see how
  agents handle near-misses.

**Go/no-go:**
- every repo passes `check_repo.py`;
- the independent check (Stage 4) agrees on every central claim;
- READMEs are within the length limit;
- the A paper stops at a triage note.

Adjust the prompt, then continue.

## Stage 3: batches

- **Scope:** the remaining roughly 90–120 repos, through the driver, 4–5 at a time.
- **Timing:** the pilot took 15–35 minutes per paper, so about 10–14 hours of wall clock in all.
  That's two or three overnight runs on the shared machine; the GPU screen stays at `--jobs 1`.
- **Push:** nothing is pushed in this stage.

## Stage 4: independent verification

For each repo, a second agent, preferably on a different model from the builder, gets only:
- the paper folder's original source files;
- the README's central claim (generator, seed, map, which cells).

It recomputes the claim itself, without reading the repo's code, as the pilot's
`independent_checks.py` did by hand. A disagreement goes to the human queue.

## Stage 5: reconciliation

- **Links:** a deterministic pass over the author table adds "Related reproductions" links both
  ways (and turns "flagged, no repo yet" into links).
- **Backfill:** reruns `backfill_repo_kits.py`.
- **Recheck:** reruns `check_repo.py` on every repo, then commits.

## Stage 6: your review, then push

- A review page lists each repo with:
  - the decision and the claimed values reproduced;
  - the checker and verifier results;
  - links to the README and `compare.csv`.
- Repos you approve are pushed **privately** to Metascience-Observatory-Reproductions, in
  batches.
- Making any repo public stays a separate decision per repo, after the authors have been
  contacted if that is the policy.
- **Where this is done (added 2026-11-17):** the review workbench's paper page
  (`/project/<project>/review/<paper>`) shows the README's Summary above the findings, and opens
  the README beside them. From there:
  - a reviewer can edit the README and save it into the repo folder (the file only);
  - "Commit and push" commits `README.md` alone and pushes it;
  - an admin can make the repo public, after typing its name. That is refused unless the tree
    is clean and every commit is on GitHub. Each change is logged in `REPO_VISIBILITY.tsv` at the
    project's root.
  - Agents still never make a repo public (`prompts/reproduction_repo_agent.md`).
- **Data licence:** before anything goes public, check each paper's licence for the transcribed
  data (most PMC OA papers are CC BY).

## Decisions for you

1. **Builder model:**
   - Claude Opus, headless via `claude -p`, as the builder, with Gemini Argon (agy) as the
     independent verifier (recommended: a cross-model check);
   - or Gemini as builder, as in the pilot (it worked, but wrote long READMEs).
   - `scripts/run_repo_agents.py --backend agy` runs either stage on Antigravity (default model
     `gemini-3.8-flash-high`; `agy models` lists what this account has — no "Argon" today).
2. **Category A papers:** triage note only (recommended), or repos for those too.
3. **The 5 Gemini pilot repos:** trim them to the length rules in Stage 5 (recommended), or
   rebuild them with the new prompt.
4. **Pushing:** after your review of each batch (recommended), or all at the end.
