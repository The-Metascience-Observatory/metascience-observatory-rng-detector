# Phase 3: plots in article PDFs, streamed (plan, 2026-11-16)

**Status (2026-11-16):** Dan chose vector plots only; raster scatter plots (3b) are on hold.
3a is built (`rngdetect pmc-pdfs`, `rngdetect/corpus/pmc_pdfs.py`, tests in `tests/test_pmc_pdfs.py`).
The 1% pilot (93,450 articles) started 2026-11-16 beside the archive screen: unit
`rngdetect-batch-pdfpilot`, 4 workers, MemoryMax 9G, output `/media/dan/24tb/rngdetect_runs/pmc_pdfs_pilot`
(symlink `runs/pmc_pdfs_pilot`), log `runs/logs/pdf_pilot.log`, script `runs/pdf_pilot.sh`.

**As built (2026-11-19).** The design below is the plan as written; where the code differs, the code is right:
- The command is `rngdetect pmc-pdfs --out RUN_DIR [--fraction F | --pmcids FILE] [--jobs N] [--fetch-threads M]`
  (README, "Supplementary spreadsheets, file sets and article PDFs"). There is no `--fetchers`, `--spool-gb`
  or `--sample`.
- The article list comes from the mirror's bucket inventory (`_inventory/<date>/*.csv.gz`), not from a walk of
  `metadata.json` files. Each article's record is read when its unit runs (`--metadata auto|mirror|bucket`).
- Each worker downloads its own unit's PDFs (8 threads) and then parses them. There are no separate fetchers,
  no spool cap and no `fetch_failed.tsv`: fetch results are in each unit's stats (`per_article`), and a unit
  where more than half the downloads failed is retried on the next run.
- The PDFs of articles with tier 1-2 hits are kept in `RUN_DIR/hit_pdfs/`; every hit also carries URL and MD5.
- `export-workbench --pmc-pdfs RUN` exists.
- The full run (fraction 1.0) is `runs/pdf_full.sh`, unit `rngdetect-batch-pdffull`.

Goal: screen the plotted data in every PMC open-access article. Download each PDF on the fly,
extract vector plot markers (and, later, scatter-plot markers in raster figures), match them against
the stream index as the earlier phases do, and delete the PDF when the article is done. Only stats
and hits stay on disk.

## What exists already

- `rngdetect/sources/pdf_vector.py`: marker families from vector PDF pages, in drawing order, with
  axis calibration (`pdf_axes`). Page cap 60.
- `rngdetect/sources/raster.py` (+ `strokes.py`): marker blobs in raster images, with a plausibility
  judgement per family (glyph identity, isolation, no lattice, no dotted lines). Raster order carries
  no data order, so these go through sorted (unordered) matching only.
- `europepmc.run_units`: the resumable GPU pipeline (CPU parse workers, GPU match, `.done` per unit,
  memory guard), used by phases 1 and 2 and the archive screen.
- `scripts/fetch_pmc_pdfs.py`: fetches a PDF from the public `pmc-oa-opendata` bucket over HTTPS and
  checks its MD5.
- The image-analysis mirror (`/media/dan/24tb/corpora/pmc_oa`, read-only for us) already has every
  article's `metadata.json`, which holds `pdf_url` with its MD5 and the `is_historical_ocr` flag. So the
  article list needs no network. It also holds the article figures as image files.

## Measured (40 local PDFs from the paper folders, mean 5.1 MB)

| Step | Time per PDF (1 core) | Sequences per PDF | Peak memory |
|---|---|---|---|
| Vector markers only | 0.5 s | 85 | |
| Vector + embedded raster images | 5.8 s (slowest 28 s) | 171 | 1.6 GB |

- **Corpus:** the bucket inventory (2026-11-07) lists 9.33 M distinct articles. Not all have a PDF;
  historical OCR scans (`is_historical_ocr`) will be skipped.
- **Vector-only CPU cost:** about 0.5 s × ~7 M PDFs ≈ 1,000 CPU-hours, which is about 4–5 days at 8–10
  workers.
- **Raster on every embedded image:** about 10× that, which is months. So raster needs a cheap
  "is this a scatter plot?" gate first (part 3b).
- **Download:** probably the real limit, at roughly 3–5 MB × 7 M ≈ 20–35 TB streamed. Days to weeks,
  depending on bandwidth. Not measured; the pilot measures it.

## Design (3a: vector)

New command `rngdetect pmc-pdfs RUN_DIR [--pmcids FILE] [--jobs N] [--fetchers M] [--spool-gb G]`.

1. **Article list.**
   - Walk the mirror's `metadata.json` files once and cache the list in the run folder: latest version
     per PMCID, `pdf_url`, MD5, OCR flag.
   - Skip OCR scans and articles without a PDF.
   - Sample for pilots: `--pmcids`, or `--sample 1%`.
2. **Units.** 25 articles per unit (~300 k units for the corpus), so `.done` files stay manageable and
   a unit is ~1 minute of work.
3. **Fetchers** (threads, default 8).
   - Download each unit's PDFs ahead of the workers into a spool dir on the NVMe
     (`~/.cache/rngdetect/pdf_spool`).
   - Check the MD5.
   - Hard cap on spool size (default 2 GB): fetchers wait when it is full.
   - Retry with backoff on network errors.
   - Log failures per article to `fetch_failed.tsv`; they are retried at the end, then reported.
4. **Parse workers** (run_units parse_fn).
   - `pdf_vector.extract(include_images=False)` per PDF in an isolated child with a timeout, as
     `extract_isolated` already does.
   - Skip PDFs over 60 pages (existing cap) and over 100 MB.
5. **Delete.**
   - When a unit is done, its PDFs are deleted from the spool.
   - An article with a hit keeps its PDF in `RUN_DIR/hit_pdfs/` (a few hundred at most), so the export
     and review don't need to refetch.
   - Everything else on disk is the per-unit `.jsonl` / `.stats.json` (pages, families, sequences,
     timing, MD5), so any article can be refetched exactly later.
6. **Resources.**
   - systemd unit with MemoryMax and swap 0, nice 10, IO best-effort 7. The watchdog applies.
   - Workers sized from the archive-screen lesson: per-PDF parse memory goes to ~1.6 GB on big PDFs,
     so start at 8 workers under a 14 GB cap and size them by the pilot's peak.
   - Disk use stays at about the spool cap plus a few GB of results.
7. **Hits → review.**
   - Hits go through the same replay check.
   - The export to the webapp project needs a `--pmc-pdfs RUN` source in `export-workbench`, with a
     finding anchor of page + figure bbox instead of table cells.
   - Then triage and repos through `run_repo_agents.py` as now.

**False positives to watch:** vector plots often draw model lines, error-bar caps and gridline ticks
as marker-like shapes. Pilot hits get a decoy-index run (as in phase 1) before the full run, to check
the 36-bit margin holds for plot data.

## Design (3b: raster scatter plots) — ON HOLD (Dan, 2026-11-16)

- **Source of images.** Prefer the mirror's figure files over images embedded in the PDF. They are the
  publisher's full-resolution figures and are already on disk (no download). The cost is a read-only
  pass over the mirror.
- **Gate.**
  - A cheap classifier keeps only figures likely to be scatter, dot or strip plots before
    `raster.extract` runs.
  - First version: downscale, then a connected-component count and size histogram (many small
    same-size blobs, few long strokes), reusing `raster.py`'s family plausibility test on a 512 px
    thumbnail.
  - Calibrate the gate on a few hundred hand-labelled figures for recall on scatter plots, and aim for
    it to pass at most ~10% of figures.
- **Cost.** Only gated figures get the full raster pipeline. The pilot measures the pass rate and the
  CPU cost.

## Pilot first (needs Dan's approval: it downloads)

- 1% random sample (~70 k articles, roughly 250–350 GB streamed, nothing kept but hit PDFs).
- It measures:
  - download rate and fetch failures;
  - parse time and memory per PDF;
  - GPU time;
  - hits per 10 k articles;
  - decoy hits.
- Then a go/no-go on the full run, with an ETA.

## Scheduling

- The archive screen (`rngdetect-batch-archives`) runs until about Nov 24 and uses the GPU and 3–12
  CPU workers.
- **Option A:** pilot during the archive screen, at 4 workers / 4 fetchers. The two runs share the GPU;
  the memory caps keep them apart.
- **Option B:** start phase 3 after the archive screen finishes.

## Open questions

1. Pilot size: 1% (~70 k), or smaller (10 k) first?
2. Run the pilot now, alongside the archive screen, or wait for it to finish?
3. Raster (3b) from the mirror's figure files, as recommended, or from the PDF's embedded images?
4. Keep the hit PDFs in the run folder (recommended), or refetch them at export?
