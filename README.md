# rngdetect

Screens figures and spreadsheets for values that are, point for point, the output of a
fixed-seed random-number generator. A hit means the plotted or tabulated numbers were produced
by a seeded `np.random`, `random`, or R call rather than measured, which is strong evidence
of simulated data presented as real.

The method generalises the PubPeer analysis of Wang et al., *Nature Biomedical Engineering*
2026 (doi 10.1038/s41551-026-01666-y), where the "individual participant" dots in Fig. 5 were
shown to be `np.random.seed(42)` draws and the Fig. 6b probabilities were `RandomState(123)`
draws. That analysis replayed one guessed program. This tool is hypothesis-free: it searches
every point cloud or numeric column against precomputed streams of about 1,100 seeds for five
generator families.

## How it works

1. **Drawing order is data order.** Matplotlib and ggplot emit markers in data order, and PDF
   and SVG files keep that order. Each marker family (same shape and size within one plot
   panel, found from the panel's clip rectangle) becomes a *sequence* of x and of y
   coordinates in drawing order. Colour groups and gap-separated clusters are also searched
   on their own.
2. **Matching is affine-invariant.** On a linear axis, coordinate = a + b·value and
   value = loc + scale·z, so raw coordinates are an affine image of the generator's standard
   stream. No axis calibration is needed to detect; tick labels are only used to report hits
   in data units.
3. **A few streams per seed cover whole programs.** For NumPy legacy, any block of normal draws
   is a contiguous window of the even- or odd-aligned standard-normal stream for that seed, and
   any uniform block is a window of the `random_sample` stream, whatever mix of calls preceded
   it. Shuffles, `randint` and `choice` consume single 32-bit words, so a block after an odd
   number of them sits in a word-shifted stream, which is indexed too. That makes 20 streams
   per seed, not every possible program. Code that reseeds inside a loop produces the same
   window repeatedly, which shows up as several blocks at one stream position.
4. **Stage A** fingerprints 4 consecutive values by two affine invariants, quantised and looked
   up in a sorted key array (range queries, tolerance scaled to the value precision).
   **Stage B** verifies candidates by least-squares affine fit and grows blocks greedily, then
   refines each block with its full fit in both directions. A mixture program (300 N(c,3),
   then 80 N(c,6), then uniform outliers) comes back as consecutive blocks on one continuing
   stream. Clipped values are set aside and re-admitted. Coarse values (for example a column
   rounded to two decimals) cannot be fingerprinted, so they get a whole-sequence correlation
   scan over the shortlist seeds instead.
5. **Stage C** is order-free: sorted observed clusters against sorted stream windows, screened
   by standardised skewness and kurtosis. It catches shuffled or sorted data, and is the only
   stage for raster images.
6. A hit on the jitter axis of a strip plot is reported as tier 3 (benign seed disclosure) and
   its seed is used to re-search the data axis of every sequence on the same page.
7. **Trend plus noise** (`rngdetect/match/trend.py`). Synthetic regression data such as
   `y = 2*x + 1 + np.random.normal(0, 0.5, n)` is not an affine image of the draws. Each
   ordered sequence is modelled as a cubic polynomial in a covariate plus scaled draws,
   y = B(x)c + s·w. The covariate is the other axis of a scatter when that axis is continuous,
   otherwise the row index. The cubic basis also covers constant, linear and quadratic trends,
   so one scan per covariate is enough. After removing the polynomial fit from y, the result
   correlates exactly (ρ = 1) with the true window once that window has had its own polynomial
   fit removed. This correlation can be computed for every offset of every stream from a few
   sliding dot products. On the GPU this is one half-precision matrix multiply per batch of
   sequences, scanning all streams. On the CPU it scans only the shortlist seeds. The top
   candidates are verified by exact least squares on [B, w], using the smallest polynomial
   degree that fits within the value precision. Evidence is counted after (degree + 2) fitted
   parameters, against the spread of the values after the trend is removed. Run
   `--matchers trend` to use only this pass. Smooth non-polynomial trends (sine, exponential,
   logistic) remain misses.
8. **Paired (x, y) matching** (`rngdetect/match/paired.py`) for scatter points without drawing
   order (raster images, and any unordered x/y family). A scatter made as
   `x = rng.normal(...); y = rng.normal(...)` puts point i at (draw s+i, draw s+n+i). The
   evidence is in the pairing: a predicted point lands on an observed marker by chance with
   probability ≈ marker density × tolerance area, so a few missed, merged or spurious markers
   cost little, unlike the order-free matcher, which needs the exact set. The scan tries every
   stream, offset (first 2,048 draws on the GPU, 256 on the CPU), point count near the detected
   count, layout (x block then y, y then x, or interleaved) and slope sign. It fits the axes
   from means and SDs, and scores the first 20 points against a dilated occupancy grid of the
   observed markers. Families of 15–400 points are tried (larger clouds are textures). The best candidates are refined by mutual-nearest assignment and least
   squares, then counted within 3× the coordinate precision. The chance rate per point is
   the larger of the uniform-density rate and the rate the same refit reaches with the x–y
   pairing scrambled, which allows for clustered markers and fitted parameters. The evidence
   is a binomial tail, less the search size and the four fitted parameters, and a match must
   explain at least half the markers. Shortlist: ~1–2 s per 100-point family on the GPU;
   all seeds with `--deep`: about a minute. It runs by default with `--gpu`; on the CPU, add it with `--matchers`.
   Found Yuan 2025 Fig. 2 (a JPEG of overlapping crosses) at seed 42 in both groups.

### Generators indexed

| generator | streams | notes |
|---|---|---|
| `np.random.seed` / `RandomState` | normal (even/odd), uniform, each also word-shifted | also covers `scipy.stats.*.rvs(random_state=int)` and unseeded SciPy draws after `np.random.seed` |
| `np.random.default_rng` (PCG64) | normal, uniform | |
| `np.random.Generator(MT19937(seed))` | normal, uniform | |
| Python `random.seed` | random, gauss (even/odd), normalvariate; random and gauss also word-shifted | `random.uniform` is affine in `random()` |
| R `set.seed` (Mersenne-Twister, inversion) | runif, rnorm (even/odd) | generated with Rscript at build time |
| MATLAB `rng(seed)` (twister) | `rand`: the NumPy legacy uniform stream (identical numbers). `randn`: from a MATLAB export | MATLAB maps `rng(0)`, `rng('default')` and a fresh session to MT seed 5489, which is indexed. `randn` uses MATLAB's unpublished ziggurat, so its streams must be exported once with `scripts/matlab_export_randn.m` (seed list from `rngdetect matlab-seeds`) into `~/.cache/rngdetect/matlab_export/`; until then the spec is skipped at build time |
| Stata `set seed s` (Stata 14+: mt64; Stata 13 and earlier: kiss32) | `runiform()` / `uniform()` and `invnormal(runiform())`, generated natively. `rnormal()`: from a Stata export | Both generators are reimplemented from Stata's manuals and reproduce every reference value printed there (mt64 is the reference MT19937-64 `init_genrand64`; kiss32 discards 100 draws after `set seed`). The launch seed 123456789 (a fresh session) is indexed. `rnormal()` uses an undocumented rectangle-wedge-tail method, so its streams must be exported once with `scripts/stata_export_rnormal.do` (seed list from `rngdetect stata-seeds`) into `~/.cache/rngdetect/stata_export/`; until then those specs are skipped |
| VBA `Rnd` (Excel/Access/Word macros, VB6, VBScript): `Rnd -1: Randomize s`, `Randomize s` in a fresh session, `Rnd(-s)`, and no seeding at all (every fresh session) | `a + (b-a)*Rnd` and `NORM.S.INV(Rnd)` (`WorksheetFunction.Norm_S_Inv`), generated natively | The 24-bit LCG of Microsoft KB 231847; reproduces VBA's published fresh-session values (0.7055475, 0.533424, …) and `Rnd(-1)` = 0.224007. `Randomize` is reverse-engineered and matches Wine's VBScript runtime bit for bit on nine seeds (`tests/test_vba.py`); not yet checked against Excel itself. Seeds that `Randomize` hashes to the same state are indexed once, the unseeded stream once. `NORM.S.INV(0)` (Excel `#NUM!`) is NaN in the index |
| Excel Analysis ToolPak, Data Analysis > Random Number Generation with a Random Seed: `atp_win` (Excel for Windows) and `atp_mac` (Excel for Mac) | Uniform and Normal, generated natively | The tool is the C library's `srand(seed)` then `rand()/RAND_MAX` per cell, read from the disassembly of the Mac add-in (Excel 16.116). Windows: Microsoft's `rand()` (`x <- 214013x + 2531011`, 15 bits out), so every uniform is k/32767; seeds above 32767 are not indexed. Mac: Apple's `rand()` (`x <- 16807x mod 2^31-1`). Normal is not `NORM.S.INV`: a bisection against the Abramowitz-Stegun 26.2.17 CDF to 3e-7, reproduced as such (variant `bisect`). The Windows variant is inferred (same source, Microsoft's `rand()`), and neither has been compared with numbers produced by Excel. Unseeded runs, the fill order across several variables and the dialog's other distributions are not covered (`rngdetect/generators/atp.py`) |

Seeds: 0 to 1023 plus the ones people type (42, 123, 1234, 12345, years 1990 to 2030, 31415,
666, 777, 999, 9999, 2^31−1, 5489 (MT19937's default seed: MATLAB's default state), 123456789 (Stata's launch seed), 2000000 (SPSS's default `SET SEED`/`SET MTINDEX`), ...). See `rngdetect/generators/seeds.py`.

Programs that repeat a fixed seed when none is set (a fresh session or run gives the same numbers):

| Program | Default | Covered |
|---|---|---|
| Stata | 123456789 at every launch | yes, both generators; hits note "also a fresh Stata session" |
| SPSS | `SET SEED` / `SET MTINDEX` 2000000 | seed indexed for the other generators; SPSS's own generators not yet (`scripts/spss_export_streams.sps`) |
| MATLAB | seed 0, which MATLAB maps to MT19937 seed 5489 | yes (`rand`); `randn` needs the export |
| MATLAB R2006b and earlier | `rand`/`randn` v5 generators at state 0 | with the export (`matlab_v5`, seed 0) |
| Excel VBA `Rnd` without `Randomize` | state 327680 at session start | yes (`vba_fresh`) |
| WinBUGS | fixed starting seed | no: generator not reimplemented |
| Simulink random blocks | seed 0; Band-Limited White Noise 23341; reset at each simulation start | no: generator not reimplemented |
| Mplus | `SEED`, `STSEED`, `BSEED` all 0 | no: generator undocumented |

Deferred: MATLAB `randn` and legacy generators (`rand('state', s)`, `rand('seed', s)`, indexed as `matlab_v5`/`matlab_v4`) without an export (`scripts/matlab_export_randn.m`, checked with `rngdetect matlab-check`), Stata `rnormal()` without an export, Excel `RAND()`/`RANDARRAY()` (cannot be seeded), the Analysis ToolPak's Random Number Generation with a blank seed and its non-normal, non-uniform distributions, WinBUGS, Simulink random blocks and Mplus (each starts from a fixed seed by default, so worth indexing if its generator becomes reproducible), Box–Muller normals in VBA, SPSS (its generators are undocumented; `scripts/spss_export_streams.sps` exports streams, starting with the 2000000 default and a fresh session), Octave, Julia, torch/jax, integer draws
(`randint`; MATLAB `randi`/`randperm` are exported for when this lands), and other families (exponential, gamma, binomial).

### Acceptance rule and evidence tiers

A match is accepted only if it is surprising relative to the search that found it. Under the
null, each point of a misaligned window lands within the residual tolerance with probability
about 2·tol / (sd·√(2π)), so a block of n points carries (n − 2)·log2(1/p) bits of evidence.
For order-free matches, only half the points count and the scale is the mean spacing, which
is conservative. The search size is streams × offsets × start positions. A match must exceed
log2(search size) by 10 bits, so fewer than 1 in 1,000 such searches would produce one by
chance. This rule adapts by itself: rounded spreadsheet columns need more points than PDF
coordinates, and a short block found against the whole index needs more points than one
found under a seed already known from the same page.

File-type tier (`screen` only): a data file saved by a program gets an extra pass against only that
program's generators (`config.NATIVE_GENERATORS`: `.dta` → Stata, `.rds`/`.rdata` → R, `.mat` →
MATLAB, `.npy` → NumPy, Excel files → VBA and the ToolPak, `.sav` → SPSS once indexed), at every
seed and offset. The smaller search lowers the bar by log2(all streams / native streams), less one
bit for testing a second family. Under the main index that is about 1.6 bits for Stata and 2 bits
for R, under one extra data point. The larger gain is coverage: without `--deep`, rounded and
order-free columns are otherwise checked only against the shortlist seeds. Every file is still
checked against every generator. Hits from this pass carry `extra.native_tier`. The corpus
runners (`europepmc`, `pmc-sheets`, `fileset`) already scan every stream and do not run it.

- **Tier 1**: ordered (or trend-plus-noise) match on a data axis, n ≥ 20, at least 30 bits beyond the search size.
- **Tier 2**: other ordered matches, or an order-free match with at least 20 excess bits.
- **Tier 3**: jitter-axis match (benign seed disclosure), or a weaker order-free match.

Independent blocks from one seed on one page corroborate each other: two or more data-axis
hits at different stream positions lift each other to at least tier 2, and to tier 1 when
their combined excess evidence reaches 60 bits. Raster hits are capped at tier 2.

Every hit carries the generator, seed, stream position, affine parameters, residuals, the
excess bits and the implied expected number of chance matches (log10), the observed and
generated values, and a reproduction snippet.

## Inputs

All inputs become `Sequence` objects (`rngdetect/sources/model.py`); matchers never see the
source. Adapters live in `rngdetect/sources/` and are chosen by extension in `registry.py`:

- **PDF** (`pdf_vector.py`): vector markers per page in drawing order; embedded images
  ≥ 300 px are passed to the raster adapter; text tables are read by `fulltext_tables.py`
  (below).
- **Tables in the paper's own full text** (`fulltext_tables.py`; JATS or Elsevier XML, HTML,
  PDF). Every route ends in `jats_tables.grid_sequences`, so cell parsing matches the Europe
  PMC screen (leading number, ±, CI, %, unicode minus, double-encoding repair).
  - **XML:** every JATS `<table-wrap>`, plus Elsevier `ce:table` CALS tables.
  - **HTML:** every `<table>`.
  - **PDF:** numeric columns are rebuilt from the page's words. Numbers that share a centre
    or a right edge within 2.5 pt form a column, which breaks at vertical gaps over 2.6 line
    pitches. Runs of 8 or more values are kept, and monotone runs (line and page numbers,
    axis ticks) are dropped.
  - PyMuPDF's `find_tables` was tried and dropped. Its line strategy needs ruled tables, and
    its text strategy turned whole two-column pages into one grid.
  - Checked on PMC4106113 Table 2: the XML and the PDF give the same two tier-1 hits.
- **SVG** (`svg.py`): `<use>`, `<circle>`, `<rect>`, `<path>` in document order with transforms.
- **Raster** (`raster.py`, PNG/JPG/TIFF): blob detection with distance-transform splitting of
  touching markers, one family per size and colour; order-free and paired matching only;
  precision 0.5 px. Line-drawn 'x' and '+' markers, which break into arm fragments, are found
  separately (`strokes.py`): per saturated hue, line filters along the marker's two arms, a
  centre where both are inked (local maxima, one per peak region; a colour layer with more
  than 5,000 candidates is texture and is skipped), and a subpixel centroid. Blob families that are just their
  fragments are flagged. Heavily overlapping markers merge and are lost, so dense strip plots are only
  partially recovered, and groups need about 30 points before an order-free match carries
  enough evidence. Each family is judged for whether it plausibly is a set of plot markers,
  and the screener skips the rest:
  - shape identity: blob masks scaled to 16×16 must match the family's median template
    (copies of one glyph), which rejects text and cell nuclei;
  - isolation: at most half the blobs may have other ink of a different family beside them,
    left/right or above/below, which rejects horizontal and rotated text and tick labels;
  - at least 9 px per blob, which rejects dither and dot hatching;
  - no lattice, which rejects pattern fills; no evenly spaced runs or chains, which rejects
    dotted gridlines and marker-decorated model lines;
  - character recognition (Tesseract, optional): images that still hold a plausible family of
    20+ blobs are read upright and rotated 90°; a family is rejected as text when over 30% of
    its blobs fall inside recognised words containing a character no marker resembles (a digit
    1 to 9, or a letter outside o, c, e, a, u, n, v, x, s, z and their capitals). Rows of
    markers misread as "oo" or "00" therefore do not count. Reading at ±45° was tried and
    dropped, because Tesseract then reads tilted triangles and squares as characters.

  Calibrated against matplotlib figures saved as PNG and JPEG at 100 to 300 dpi (all series
  pass) and 16 randomly sampled biomedical papers whose blob families were text, histology,
  hatching or dotted lines (10 of 424 families pass, none with 30 or more points).

  Two plot-canvas gates, added 2026-11-08 after CT scans produced false marker families:
  - **Image level:** an image whose modal colour has luminance below 180 is not screened at
    all. That covers CT, MRI, X-ray, fluorescence, photos and satellite maps. Each file's
    result records the count as `images_skipped.dark_background`.
  - **Family level:** a family is rejected when less than half of its padded bounding box is
    background. This catches photos, maps, renderings and scan panels in composite figures.
  - **Measured but not gated:**
    - The grey-level entropy of the ink: anti-aliased colour scatters measure 4.0–4.8 bits,
      the same as photos.
    - The background fraction in a ring around each marker: dense real scatters measure 0.1–0.35
      because their neighbours are other markers, like specks on tissue.
  - **Calibration:** 327 images with plausible families, from a 345-paper neuroimaging-heavy
    corpus, checked by eye. The Yuan 2025 Fig. 2 JPEG positive passes, with a background fraction of 0.96.
- **Tabular** (`tabular.py`): every numeric column and, for wide sheets, every numeric row;
  precision inferred from the number of decimals.
  - Spreadsheets and text: xlsx, xlsm, xlsb (calamine), xls, csv, tsv, txt.
  - Statistics packages, via pyreadstat:
    - SPSS: sav, zsav, por;
    - Stata: dta;
    - SAS: sas7bdat, xpt.

    Labelled variables give their stored codes, and variable names become the labels.
  - R: rds, RData, rda, via pyreadr. R itself is never run, because R before 4.4 can run code
    from a crafted file (CVE-2024-27322).
  - MATLAB: mat. Versions 4 to 7 are read with scipy.io and version 7.3 with h5py. Each numeric
    variable is a sheet: a vector is one column, and a matrix keeps its columns. Struct fields
    become `s.field` and cell array entries `c{k}`.
- **Archives** (`archive.py`): zip, rar (`unrar`), 7z (`7z`), tar, tar.gz/tgz, and gz.
  - Each supported member is copied to a private temporary file and read by its own adapter.
  - Nested archives are opened 2 levels deep.
  - Hits name the member as `archive.zip::dir/file.sav`. `archive.local_path` turns that name
    back into a real file.
  - Skipped members are listed in the result's `archive_members_skipped`: encrypted members, links
    and devices, and anything past the caps (512 MB per member, 2 GB per archive).

Adding a channel (HTML figures, PPTX charts, Plotly JSON) is one module plus a registry entry.

## Commands

```bash
pip install --break-system-packages --user -e .
rngdetect build-index --jobs 12          # once; ~2 min, 7.5 GB in ~/.cache/rngdetect/index
rngdetect extract paper.pdf              # list the sequences an input yields
rngdetect screen paper.pdf               # screen one file, print hits
rngdetect screen folder/ --out runs/x --jobs 16   # corpus run, one JSON per file, resumable
rngdetect summary runs/x --csv runs/x.csv         # ranked table
rngdetect verify runs/x/paper.pdf.json --table    # reproduction script + point-by-point table
```

Set `RNGDETECT_INDEX` to put the index elsewhere.

Corpus runs default to half the CPUs at niceness 10, with one math thread per worker, so the
machine stays usable. `rngdetect coverage runs/x` reports what fraction of files offer usable
vector, raster or tabular input: a usable raster point cloud is a plausible marker family with
at least 30 points; a usable vector sequence has at least 20.

### GPU

`--gpu` moves the two dense scans to a CUDA GPU through PyTorch: the order-free window-moment
pre-screen and the sliding correlation for coarse columns. The GPU only proposes candidates.
Every candidate is verified exactly, in float64 on the CPU, by the same code as the CPU path,
and the tests check that both backends return identical hits.

| 4 test files (2 raster-heavy papers, Fig. 6b, coarse csv) | time |
|---|---|
| CPU, shortlist seeds | 66.7 s |
| `--gpu`, shortlist seeds | 6.4 s |
| `--gpu --deep`, all 1,102 seeds | about 25 times the `--gpu` time |

`--deep` extends order-free and coarse matching from the 30 shortlist seeds to every indexed
seed. It is impractical on the CPU (minutes per cluster) and usable on the GPU, but each worker
then keeps the whole index resident (about 1.4 GB of GPU memory), so run it with fewer workers,
for example `--jobs 4`. GPU workers start with `spawn`, since CUDA does not survive `fork`.

The index holds 26,489 streams (1,104 seeds × 24 stream types, R and Stata limited to seeds
below 2^31) of 16,000 draws, with 388 million fingerprints in one sorted shard per stream type.
Sharding keeps the build under 1 GB of memory and lets a new generator be added as a shard. The VBA streams add 6,624 more (1,104 seeds × 3 seeding modes,
minus `Rnd(-0)`, plus the one unseeded stream, each uniform and `NORM.S.INV`) once the index is rebuilt.

## Europe PMC tables (corpus run)

`rngdetect europepmc` screens every table in a local Europe PMC JATS dump: gzipped shards of
`<article>` elements, by default
`/media/dan/data/metascience_datasets/datasets/europepmc_oa_fulltext-xml_2026-07-25`, 1,277
shards with 7.96M articles. Nothing is downloaded.

```bash
rngdetect build-index --decoy                     # once: same stream types, random seeds nobody types
rngdetect europepmc --out runs/europepmc --jobs 8                 # all shards, resumable
rngdetect europepmc --out runs/europepmc_decoy --index ~/.cache/rngdetect/index_decoy --shard-list S
```

- **Tables** (`sources/jats_tables.py`) are read as XHTML (with `colspan`/`rowspan` expanded) or
  OASIS tables.
  - Every numeric column becomes a sequence, plus every row of a table with 8 or more columns.
  - The leading number of each cell is read: `12.3 ± 4.5`, `0.85 (0.80–0.90)`, `23 (45%)`,
    unicode minus and thousands separators are handled.
  - When most cells of a column also carry a second number, after `±` or `(`, that is its own
    sequence.
  - Censored values (`<0.001`) and ranges are not numbers.
  - Precision comes from the printed decimals.
  - The dump is double-encoded (UTF-8 read as Latin-1 and re-encoded), so a minus sign arrives
    as `âˆ'` and `±` as `Â±`. `fix_text` re-decodes each such run before parsing. Without that, negative
    numbers are lost.
- **Margin**: a corpus run accepts a match only 36 bits beyond its search size (`--margin-bits`),
  about 10 + log2(4·10⁷ sequences). That keeps the expected number of chance hits across the
  whole corpus below about 1/1000. Sequences that could not reach that bar even with a perfect
  match are dropped before matching.
- **Pipeline**: three stages, so the CPUs and the GPU stay busy at the same time.
  1. **CPU workers** (half the cores minus 2, nice 10, one math thread each) parse a shard.
     They prepare each column's fingerprint key ranges and, for coarse columns, its centred
     correlation query.
  2. **GPU, main process**:
     - Fingerprint lookup (`index/gpu_lookup.py`): every shard's sorted keys are resident
       (~6 GB). Range queries for thousands of columns run as one batched `searchsorted`,
       bounded to about 7 GB of working memory. The result equals `StreamIndex.query`.
     - The coarse correlation scan uses a fused Triton kernel (`match/gpu_fused.py`). It
       compares the leading 64 or fewer values of each coarse column (fewer than half its points
       usable by fingerprints) with every window of every stream, in fp16 with fp32 sums, and
       writes out only windows above a precision-based threshold. That takes about 0.8 ms per
       column on an RTX 5090, against 25 to 40 ms with the unfused batched products.
     - Columns with fewer than 3 distinct values left after clipping are skipped. Their
       normalised noise can exceed r = 1 and overflow the candidate buffer.
  3. **CPU workers** verify candidates in float64. When a column of an article matches, the
     other columns of that article get a known-seed scan.
  - Trend-plus-noise matching is not run on tables.
  - The full corpus takes about 2.6 h, at 800 articles/s.
- **Output**:
  - `tables/<shard>.jsonl`: hits, each with `context` giving the pmcid, table, column and rows.
  - `<shard>.stats.json`: counts per shard.
  - `<shard>.done`: marks a finished shard, so a rerun resumes.
  - `manifest/<shard>.jsonl`: supplement and PDF links per article, for the spreadsheet and PDF
    phases.
- **Checks**:
  - `benchmark/plant_jats.py` appends synthetic articles with seeded table columns to a real
    shard. All 6 are recovered at the corpus margin (NumPy legacy normal and uniform, Python
    `random.gauss` as `mean ± SD` cells, `default_rng`, and a 12-value column), with no hits
    among the 300 real articles.
  - The decoy index measures the chance-hit rate on real shards.

### Reviewing the table hits

    rngdetect review-tables --run runs/europepmc_tables_v2 \
        --triage runs/europepmc_tables_v2_review.csv --out runs/europepmc_tables_v2_reviewer.html

This builds one self-contained HTML page with no network access, one card per article.
- The page shows each hit table re-extracted in full from its shard. Matching cells are
  highlighted, and cells outside rounding are outlined.
- Click a hit to see its observed and generated values side by side. Each hit also has its
  replay snippet.
- The page also shows the caption, footnotes, the paragraphs citing the table, and sentences
  about simulation.
- Article context comes from `RUN/review_context.json`.
- Verdicts are saved in the browser:
  - Shortcuts: `1`–`5` set a verdict, `j`/`k` move, `n` jumps to the next unreviewed article.
  - Export them to CSV, and import that CSV to restore them.
- For localhost access, `.claude/launch.json` defines a `reviewer` static server (port 8765).

Each confirmed case is written up as its own git repository (published values, replay
scripts, checks, write-up), which does not depend on `rngdetect`.
- **Location:** inside the case's paper folder, named after the case. For example,
  `forensic_metascience_papers/rng_europepmc_screen/10.1155--2014--198015/PMC4106113-liver-volumes/`.
- **GitHub:** each is pushed as a **private** repository to the
  [Metascience-Observatory-Reproductions](https://github.com/Metascience-Observatory-Reproductions)
  organisation. A case is made public only once its report has gone out.

## Replay kits

Every exported paper folder gets `forensic_review_rng/replay/`, which is runnable code that
regenerates each matched value. It is written by `rngdetect.report.replay_kit` from the screen's
own fits and checked when written. The kit contains:
- `published_values.csv`: every matched value with its table cell or spreadsheet cell, the
  printed cell text, and its rounding tolerance.
- `replay.py`: plain NumPy, with no `rngdetect` import. It has one section per block: seed, stream
  positions, and the roundest parameters that still reproduce every value (`750 + 1500 * u`, not
  `749.999…`). The parameters come from the screen's fit, or from a minimax fit when the fit
  misses by a hair. It writes `compare.csv` (published, generated, diff) and exits non-zero unless
  every claimed value is within half its printed rounding step. Values within one unit of the last
  printed digit are counted separately.
- `replay.R` for R streams, and `replay.m` with an MT19937 state file for streams MATLAB's
  `rng(seed); rand` emits identically (it also runs in Octave).

The export runs each replay and checks that the emitted code computes exactly what the
detector's stream definitions give. It records the outcome in each finding as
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
PYTHONPATH=$TK/src:$TK/copy_paste_detector/src:. <toolkit python> -m rngdetect.cli \
    export-workbench runs/cerebrolysin_final <papers>/cerebrolysin_papers --only-known-papers --push
```

- The run is a *component* run: shown beside the paper's review, never chosen as
  the review (latest run, verdict, numeric channel, worst severity).
- One finding per (file, page, generator, seed); its `computed.blocks` lists every
  matched block and `computed.replay` regenerates the values.
- Every row is quarantined (severity 3 for tier 1, 2 for tier 2) with the reason
  stated: a match shows the values are seeded-generator output, not that the paper
  misrepresents them, and precision on real papers is not yet measured.
- A screened paper with nothing testable is filed with channel state `refused`
  ("nothing testable"), never as a clean result; a failed screen is `unknown`.
- `--only-known-papers` exports only papers the database already holds for that
  project, so a corpus screen does not add hundreds of papers that carry nothing
  but an RNG run. Without it, every screened paper is exported.
- `--dry-run` builds and validates every document against the toolkit's schema and
  producer rules and writes nothing. A summary is written beside the run directory
  (`<run>.workbench_export.json`), including files outside any paper folder.

## Tests and benchmark

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests -q
python3 benchmark/make_positives.py benchmark/out
python3 benchmark/run_benchmark.py benchmark/out
```

The tests build a small index in a temp dir and check: stream equality with the real
libraries (including interleaved calls and shuffles), fingerprint round trips with noise and
rounding, block recovery of the PubPeer Fig. 5 program, the shuffled Fig. 6b program via the
sorted matcher, per-group reseeding, coarse columns, rejection of real data, one seeded figure
through PDF, SVG, PNG, xlsx and csv, and the end-to-end screen and report.

The benchmark (24 cases, all as expected on the full index):

| case | result |
|---|---|
| PubPeer Fig. 5 program (seed 42, 16 × 400 mixture with clipping), PDF and SVG | tier 1, every block recovered with its stream position |
| PubPeer Fig. 6b program (RandomState(123), shuffled), PDF and SVG | tier 2: Placebo at position 0, DMT-harmine at position 31 of the word-shifted stream |
| default_rng, Python random.gauss, R rnorm/runif csv | tier 1 |
| xlsx rounded to 1 to 2 decimals; csv rounded to 2 decimals | tier 1 |
| values sorted before plotting | tier 2 (order-free) |
| lognormal on a log axis | tier 1 |
| reseeding inside a loop (4 identical groups) | tier 1, four blocks at one stream position |
| exp(normal) on a linear axis | no hit (documented limit) |
| real-looking data in PDF, SVG, PNG, xlsx | no hit |
| dense 6,400-marker figure as PNG | no hit (markers merge; documented limit) |
| linear trend + NumPy normal noise (seed 42); quadratic trend + Python `random.gauss` (seed 1234) | tier 1, kind `trend`, degree 1 and 2 |
| MATLAB default state (`rng('default')`), two `rand` columns | tier 1 on the seed-5489 uniform stream |
| linear trend + noise from a seed outside the index | no hit |
| Stata 14+ `set seed 2024`, `120 + 15*invnormal(runiform())` to 1 decimal, csv | tier 1 on `stata_mt64:normal:invnormal` |
| Stata 13 fresh session (kiss32 launch state), `10*uniform()` to 3 decimals, csv | tier 1 on `stata_kiss32:uniform`, seed 123456789 |

## Limits

- Only vector figures carry drawing order. Raster figures go through the weaker order-free path.
- Sorted data is caught by the order-free matcher. Log axes are fine for lognormal data
  (the log of exp(normal) is affine in the stream), but other non-affine transforms, and
  generators or seeds outside the index, are misses.
- Rounded columns are only scanned against the shortlist seeds by default (`--deep` scans all).
- Raster plausibility still admits some text: slanted (45°) category labels, small labels the
  OCR misses, and some schematic dotted lines. Raster coverage counts are therefore upper
  bounds. A manual audit of the cerebrolysin papers flagged with a usable raster cloud (19 of
  792; 15 rendered) found 3 real individual-data clouds, 3 summary-marker plots (means on
  lines, Kaplan-Meier censor marks) and 9 noise; before OCR, 1 of 11 sampled was real. This costs compute, not
  false hits: the evidence rule keeps text clouds from matching.
- The order-free matcher needs the complete multiset of a block; a few lost markers (overlap,
  markers touching an axis line) defeat it. The paired matcher tolerates lost markers but
  needs both axes to come from one stream in one of its layouts, offsets within the first
  2,048 draws (256 on the CPU), and grey or black stroke markers are not yet extracted (only
  saturated colours).
- A hit shows that the values came from that seeded generator. It does not by itself prove
  intent; reports say "consistent with simulated values" and leave interpretation to a human.
- Constant offsets or affine relations *between* columns of a spreadsheet (PubPeer comments 2,
  4 and 5 on the same paper) are a different detector and not implemented here.
