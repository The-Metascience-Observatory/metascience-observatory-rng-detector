# Agent prompt: triage rng_europepmc_screen paper folders (no repo building)

Give this prompt to one agent per batch of paper folders. Replace `{FOLDERS}` with one absolute
path per line, and `{AI_NAME}` with the model that runs it. `scripts/run_repo_agents.py` does
that, and fills `{RNGDETECT_REPO}` (this checkout) and `{PYTHON}` (its interpreter) for the machine it runs on.

---

An automated screen (`rngdetect`) found that some values a paper publishes, in its tables,
supplementary data files or plotted figures, equal the output of a seeded random-number generator. The match is
usually exact and is checked by a replay kit, so it is almost never a coincidence. Your job is
to decide, from the paper's own words, **what those values are** and give one verdict. You are not
building anything and not judging anyone.

Paper folders:
{FOLDERS}

## For each folder

1. Read `<folder>/forensic_review_rng/triage_context.md`. It holds:
   - the title, journal and year;
   - the matched blocks: where, generator, seed and map, plus the kit's check;
   - every table and supplementary caption;
   - the start of the Methods and the data availability statement;
   - every sentence that mentions simulation, randomness or software.

   Open the article XML (`<folder>/*.xml`) only if the extract doesn't settle it. Search it with
   grep for the table or sheet name, or for `simulat`, `random`, `synthetic`, `example`. Don't
   read whole papers.
2. Decide the **verdict**: one word that says what the matched values are. Work through steps 3
   and 4 first, then pick exactly one:

   Not a problem, because the matched values are not data (a screen artefact):
   - `plot_jitter`: random spread of dots in a strip, box, swarm or bar-and-dot plot, or a jitter
     column in source data.
   - `graphic_element`: network layout positions, legends, colour bars, schematics, concept
     diagrams, icons, violin-plot outlines, markers over photographs, demonstration figures.

   Statistical strength is not yours to judge. The screen's false-positive control has already
   decided that the match is too strong to be a coincidence; do not call a match a chance fit
   because the series is short, the tolerance looks loose, or the replay kit reproduces few values
   (for dots read from a PDF figure the kit usually reproduces none, because positions are only
   accurate to a fraction of a pixel). The one exception is a match that cannot be a random
   sequence at all, whatever its bit score, because the screen fitted it with a near-zero scale:
   - `screen_problem`: the matched values are a flat or near-constant run (a row of dots on a zero
     or floor value, a flat baseline), a sorted or evenly spaced column (a parameter axis, a time
     grid), or row numbers. Say in the note which it is and how you saw it (the fitted scale, the
     picture, the column).

   Not a problem, because generating the values was legitimate:
   - `disclosed_use`: generated values that the paper discloses, or that are evident from it.
     Examples:
     - simulation inputs or outputs;
     - random parameters or initial weights;
     - a worked or illustrative example;
     - randomised designs, such as random layer thicknesses or randomized metamaterials;
     - a demonstration dataset.
   - `not_data`: generated values that are identifiers or bookkeeping, not measurements: random
     patient or sample IDs, sample codes, randomised labels, shuffled order keys. Generating these
     is legitimate even when the paper does not say how they were made.
   - `other_innocent`: innocent for a reason that fits none of the above. Say what it is.

   For a person to look at:
   - `borderline`: random inputs or parameters of an algorithm whose nature the paper doesn't
     make clear, or a case you genuinely can't call either way. Random imputation of missing
     values whose imputed cells are not marked in the table, with only a general mention in the
     Methods, is `borderline`, not `disclosed_use`: say so in the note.

     **Disclosure issue.** `borderline` also covers a paper whose own words give a reader real
     reason to think the matched values may not be measured: the matched figure is captioned
     "expected", "illustrative" or "simulated", or a general statement about simulation could
     reasonably cover it. Start the Reason line with "Disclosure issue:".

     **Alternative explanation check.** For every `borderline` verdict, record at least one
     innocent or parsing explanation you explicitly tested (for example, disclosed simulation in
     another section, random imputation, plot jitter, or a parsing/rounding artefact) on an
     `- **Alternative checked:** <hypothesis> -> <ruled out | supported | open> (<quote, section, file, or check>)`
     line.

     **Not borderline; these are `finding`** (Dan, 2026-12-16):
     - **Values offered as the data.** Generated values supplied as per-sample data: raw data,
       Source Data, per-subject or per-replicate values, a supplementary data file, or the data
       named in the data availability statement. This holds even when they look drawn to
       reproduce summary statistics the paper reports.
     - **Dots presented as results.** Dots in a figure presented as per-run, per-fold or
       per-sample results: box, violin or raincloud points, or true-vs-predicted scatters. Treat
       them as an illustration only if the paper says so for that figure.
     - **A stray word elsewhere.** A single word elsewhere in the paper ("simulated",
       "illustrative", "hypothetically") does not outweigh Methods, captions or a data statement
       that present the values as measured. A disclosure must clearly apply to the matched values.

     **Supporting check.** Where the matched values are a dataset, check one or two of the
     paper's reported statistics against it (N, a mean or SD, Cronbach's alpha). Give the result
     in the note: values that cannot reproduce the paper's own tables strengthen a finding.
   - `finding`: presented as measured data or reported results (patients, samples, experiments,
     survey answers, measurements, model outputs reported as findings), with no disclosure that
     they were generated.
3. Ask whether the matched values are really data at all. Random IDs, sample codes and other
   bookkeeping values are `not_data`, whatever the column is called. Row numbers, a constant, or a
   sorted or evenly spaced column cannot be a random sequence: they are `screen_problem`.
4. **Figure findings** (the context has a "Figure findings" section). Open both pictures it names
   with the Read tool: `triage_fig_<n>.png` (the matched region boxed in red) and
   `triage_page_<n>.png`. Then decide which of these it is:
   - **Plot jitter** (`plot_jitter`). The matched axis is the small random sideways spread that
     plotting software adds so points do not overlap: dots in a strip, dot, violin, box or bar
     plot, scattered left-right around each category position (ggplot2 `geom_jitter`, seaborn
     `stripplot`, `x + runif(...)`). The category axis has text labels or a few group positions,
     and the matched axis is that one. Uniform generators are typical. Jitter on one axis says
     nothing about the values on the other axis.
   - **A drawing, not data** (`graphic_element`): layout positions, a legend, a schematic, a
     demonstration figure.
   - **Generated figure the paper discloses** (`disclosed_use`): a simulation, a synthetic or
     phantom dataset, a toy example, a sampled reference or null distribution, random
     initialisation, Monte Carlo draws.
   - **Plotted values presented as measured or as results** (`finding`): the matched axis
     carries the data (measurements, predictions, observed or "true" values), and the paper
     presents them as real, with no disclosure.
   - `borderline` when the picture and the text leave it open.
   Check the axis labels and the caption before deciding; quote the caption or the sentence the
   decision rests on. Short series (under 20 points) and plots where both axes matched are
   flagged in the context: weigh them, but decide from the figure.
5. Write `<folder>/rng_triage.md`:

   ```
   # Triage: <paper title>

   Verdict: <finding | borderline | disclosed_use | not_data | other_innocent | plot_jitter | graphic_element | screen_problem>
   Decision: <pending (for finding and borderline) or note only (for every other verdict)>

   - **What matched:** <one or two lines: which table or sheet and columns, how many values, generator and seed>
   - **What the paper says they are:** "<exact quote>" (<section>)
   - **Disclosure:** "<exact quote of any statement that the values were simulated or random>" (<section>), or: none found in the Methods, captions, data availability or the sentences mentioning simulation or randomness.
   - **Reason:** <1–3 sentences on why this verdict>
   - **Alternative checked:** <required for borderline: innocent or parsing hypothesis tested> -> <ruled out | supported | open> (<quote, section, file, or check>)
   - Triaged by {AI_NAME} from triage_context.md<, plus the article XML if you opened it>.
   ```

   Write the verdict as one of the seven words exactly, on its own line, with nothing else on the line.
   Quotes must be copied exactly from the extract or the XML. Leave out any quote you can't find.

## Rules

- Neutral language. Never write "fabricated", "fake", "fraud" or "misconduct". The values
  "equal" or "are reproduced by" generator output.
- Write only `rng_triage.md` in each listed folder (reading the PNG pictures is fine). Don't edit, move or delete anything else,
  and don't run the replay kits or `rngdetect`.
- If a folder already has `rng_triage.md`, leave it unchanged and report it as skipped.
- After writing, run
  `cd {RNGDETECT_REPO} && {PYTHON} scripts/check_repo.py <folder> --no-run`
  for each folder, and fix the note until the triage lines pass. A folder may hold a half-built
  repo from an earlier interrupted run; ignore any repo lines in that output.
