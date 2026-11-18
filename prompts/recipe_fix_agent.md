# Write out the complete generating code in one reproduction README

Repository: `{REPO}`
Scratch folder (outside the repository, for anything you need to run or compare): `{SCRATCH}`

The README's `## Finding` section opens with a code block meant to show how the published values
were generated. In this repository the block is incomplete. The QA gate says:

    {PROBLEM}

Replace that block with the **complete program** that generates every value the README claims as
reproduced.

## Rules for the block

- Same language as now (MATLAB if the stream is MATLAB's default, Python for NumPy, R for R).
- Runnable as it stands: imports, seed, every column and block with its own constants, the
  derived columns, in the order the stream positions imply (seed once, draw in order) where the
  repository's `replay.*` does it that way. Plain generating code: no checking, no reading the
  published files, no printing beyond what helps a reader (printing the generated columns is fine).
- Never leave code out: no `...` or `…` anywhere in the block, not even in comments (write
  "Cells 1-72", not "Cell 1 ... Cell 72"), no "17 more columns", no "constants in replay.py",
  no "the same way", no "etc". A MATLAB line continuation `...` at the end of a code line is fine.
- Take every constant, stream position and rounding rule from the repository's own `replay.py`,
  `replay.m`, `replay.R` or `checks.py`. Never invent one. Keep short comments naming the
  published column or table each line generates.
- If the complete program is over 100 lines: save it as `generate.py`, `generate.m` or
  `generate.R` in the repository, show its first part in the README, and end the block with the
  comment line `first N of M lines; the full program is generate.<ext>`. Otherwise do not add a
  file.

## Check it

1. Save the block as a file in the scratch folder and run it there on its own: `python3 file.py`,
   `Rscript file.R`, or `octave --no-gui --quiet file.m` (Octave's `randn` differs from MATLAB's,
   so for MATLAB this only checks that it runs; check MATLAB values with the repository's
   `zig_randn_from_state.m` or the NumPy port in `replay.py` if it has one).
2. Show that its values equal the published values of every claimed cell at their printed
   precision: write a short comparison script in the scratch folder against `compare.csv`'s
   published column (or the repository's published-values file) and run it. Every claimed cell
   must match; if one does not, fix the block, never the claim.
3. Run the gate's own check from the rngdetect repository and make sure it prints nothing:
   `/home/dan/anaconda3/bin/python -c "import sys; from pathlib import Path; from rngdetect.report import recipe_check as r; print(*r.problems(Path(sys.argv[1])), sep='\n')" {REPO}`

## Limits

- Edit only the code block under `## Finding` in `README.md` (and add `generate.<ext>` if over
  100 lines). Keep the bullets, the run instructions and every other section unchanged, except a
  sentence that described the old shortened block.
- Don't run git at all, and don't touch anything outside the repository and the scratch folder.
  The driver commits and pushes.
- Final message, under 80 words: the language, the number of lines in the block, how many
  claimed cells your comparison matched (e.g. "672 of 672"), and anything you could not do.
