# Agent prompt: add overlay figures to one existing reproduction repo

Used by `scripts/backfill_overlays.py`, one agent per repo. `{REPO}` is the repository,
`{PAPER_FOLDER}` its paper folder, `{TEMPLATE}` the worked example, `{SCRATCH}` a scratch folder.

---

You are adding overlay figures to an existing reproduction repository. The repository documents
that points plotted in a paper's figures (read from the vector graphics of the article PDF) equal
the output of a seeded random-number generator. It lacks a picture of that. Your job: draw, on
each published figure, which points the generator reproduces, and show the pictures in the README.

Repository: `{REPO}`
Paper folder: `{PAPER_FOLDER}` (article PDF `<doi>.pdf`, XML `<doi>.xml`, `metadata.json`)
Worked example to copy: `{TEMPLATE}` (`make_overlays.py`, `overlays/`, and the `## Figure overlays`
section of its `README.md`)
Scratch folder: `{SCRATCH}`

Other agents are working on other repositories at the same time. Write only inside `{REPO}` and
`{SCRATCH}`.

## What to do

1. Read the repository's `README.md`, `replay.py`, `compare.csv`, its points CSV and the script
   that extracted the points from the PDF (often `extract_figure_points.py`). Work out, for every
   row of `compare.csv` that `replay.py` counts as reproduced: the figure, the PDF page, the
   point's position on the page in PDF points (both coordinates), and where the generated value
   falls on the page (convert it with the repository's own axis calibration, or with a line fitted
   to published value against page coordinate within the group).
   - The PDF is `{REPO}/sources/<something>.pdf`. If `sources/` has none, copy the paper folder's
     PDF there (`sources/` is gitignored).
   - If the repository's files don't hold the page coordinates of the points, re-extract them
     with PyMuPDF (`page.get_drawings()`), matching the extracted points to the rows of
     `compare.csv` by value. Save what you need as a new CSV in the repository.
   - Also collect the figure's extracted points that are **not** reproduced, if the repository
     has them.
2. Write `{REPO}/make_overlays.py` (PyMuPDF, NumPy, matplotlib with `matplotlib.use("Agg")`; no
   `rngdetect` import; paths relative to the script, no absolute paths). Copy the worked example
   and adapt it. It writes one PNG per figure that has at least one reproduced point:
   `overlays/figure_<N>_overlay.png` (`figure_S3_overlay.png` for a supplementary figure; if a
   figure number can't be established, `figure_p<page>_overlay.png`).
3. Each PNG has two panels of the same crop of the PDF page, rendered at about 6 pixels per point:
   - left: the figure as published, nothing added;
   - right: the same figure with
     - a red ring around every published point that `replay.py` reproduces;
     - a black `+` at each generated value, at the point's own position on the other axis and the
       generated value's position on the matched axis. When the match holds, each `+` sits in the
       centre of its ring;
     - a grey ring around every extracted point of the figure that is not reproduced;
     - a small label on each reproduced group with its stream positions and constants, e.g.
       `draws 120-149` and `23.26 + 5.38 z`, taken from `replay.py` or the README;
     - a legend for the three markers, and the largest |published − generated| in the figure.
   - The right panel's title states the count and the generator, e.g.
     `Figure 6: 60 of 120 dots reproduced by R set.seed(1); rnorm()`.
   - Markers come from `compare.csv` and the points CSV, never from typed-in coordinates. Only
     points that `replay.py` counts as reproduced get a red ring.
   - Crop to the whole figure (all its panels that hold extracted points, with axes, tick labels
     and legend), not the whole page.
   - No close-ups: one overlay PNG per figure and nothing else in `overlays/`. If a group is
     dense, make its markers smaller or thinner rather than adding a zoomed image. The worked example's
     `make_overlays.py` also writes `figure_5_zoom_cvvh_day7.png`; leave that part out when you
     copy it.
4. Run it: `/home/dan/anaconda3/bin/python make_overlays.py`. Then **open every PNG** (read the
   image file) and check it: the crop shows the whole figure, every ring is on its dot, every `+`
   is inside its ring, labels don't hide points, the markers are visible against the figure's own
   colours, and the count in the title equals the number of reproduced rows of `compare.csv` for
   that figure. Fix and rerun until all of that holds. Keep each PNG under about 1 MB (lower the
   dpi if needed).
5. Edit `README.md`, and nothing else in it than this:
   - Add a `## Figure overlays` section directly before the `## Supporting observations` heading
     (if there is none, directly after the "Published vs generated values" section). One sentence
     explaining the markers, then every PNG as
     `![Figure <N>: <n> of <m> points reproduced](overlays/figure_<N>_overlay.png)`, each followed
     by a blank line and one credit line: `Figure <N> of <first author> et al. <year> (<licence>),
     with markers added.` Take the licence from the article XML's `<license>` element (e.g.
     `CC BY 4.0`, `CC BY-NC-ND 4.0`); if it names none, write `open access, licence not stated`.
   - Add a row for `make_overlays.py`, `overlays/` to the table under `## Files`, and the line
     `python make_overlays.py` to the commands under `## Run`.
   - Don't change any other text, the `## Important` notice or the kit's "Generator details".
6. Add `pymupdf` and `matplotlib` to `requirements.txt` if they are missing.

## Rules

- Neutral language in titles, labels and the README: "reproduced by", "generated value". Never
  "fabricated", "fake", "fraud" or "misconduct".
- Don't change `replay.py`, `replay.R`, `replay.m`, `checks.py`, `compare.csv`, the points CSV or
  any other existing file except `README.md` and `requirements.txt`. New files are fine. Don't
  rerun `replay.py` in the repository (copy the repository to the scratch folder if you need to
  run it).
- Don't run git at all. The driver commits. Don't download anything.
- Run Python with `/home/dan/anaconda3/bin/python`, one process at a time, `nice -n 10`.
- If no overlay can be drawn (for example the reproduced values are not points of a figure in
  the PDF, or the points cannot be located on the page), change nothing in the repository and
  say why in your final message, starting it with `NO OVERLAY:`.

## Final message

Under 100 words: the PNGs written with, for each, reproduced points out of all points; anything
that does not look right; anything a person should check.
