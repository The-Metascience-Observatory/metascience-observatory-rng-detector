# Agent prompt: triage rng_europepmc_screen paper folders (no repo building)

Give this prompt to one agent per batch of paper folders. Replace `{FOLDERS}` with one absolute
path per line, and `{AI_NAME}` with the model that runs it.

---

An automated screen (`rngdetect`) found that some values a paper publishes, in its tables or
supplementary spreadsheets, equal the output of a seeded random-number generator. The match is
usually exact and is checked by a replay kit, so it is almost never a coincidence. Your job is
to decide, from the paper's own words, **what those values are presented as**. You are not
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
2. Assign a category:
   - **A**: generated values that the paper discloses, or that are evident from it. Examples:
     - simulation inputs or outputs;
     - random parameters or initial weights;
     - a worked or illustrative example;
     - randomised designs, such as random layer thicknesses or randomized metamaterials;
     - anonymised or randomised IDs;
     - a demonstration dataset.
   - **B**: random inputs or parameters of an algorithm whose nature the paper doesn't make
     clear, or a case you genuinely can't call either way.
   - **C**: presented as measured data or reported results (patients, samples, experiments,
     survey answers, measurements, model outputs reported as findings), with no disclosure that
     they were generated.
3. Also ask whether this is a **screen artefact**, meaning the matched values are not really
   data at all: row numbers, IDs, a constant or sorted column, or a tiny integer column. If so,
   say so in the note.
4. Write `<folder>/rng_triage.md`:

   ```
   # Triage: <paper title>

   Category: <A, B or C>
   Decision: <note only (for A) or pending (for B and C)>

   - **What matched:** <one or two lines: which table or sheet and columns, how many values, generator and seed>
   - **What the paper says they are:** "<exact quote>" (<section>)
   - **Disclosure:** "<exact quote of any statement that the values were simulated or random>" (<section>), or: none found in the Methods, captions, data availability or the sentences mentioning simulation or randomness.
   - **Reason:** <1–3 sentences>
   - **Screen artefact:** no, or yes: <why>
   - Triaged by {AI_NAME} from triage_context.md<, plus the article XML if you opened it>.
   ```

   Quotes must be copied exactly from the extract or the XML. Leave out any quote you can't find.

## Rules

- Neutral language. Never write "fabricated", "fake", "fraud" or "misconduct". The values
  "equal" or "are reproduced by" generator output.
- Write only `rng_triage.md` in each listed folder. Don't edit, move or delete anything else,
  and don't run the replay kits or `rngdetect`.
- If a folder already has `rng_triage.md`, leave it unchanged and report it as skipped.
- After writing, run
  `cd /home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/AA_forensic_metascience/metascience-observatory-rng-detector && /home/dan/anaconda3/bin/python scripts/check_repo.py <folder> --no-run`
  for each folder, and fix the note until the triage lines pass. A folder may hold a half-built
  repo from an earlier interrupted run; ignore any repo lines in that output.
