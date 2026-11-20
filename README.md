# rngdetect

Screens figures and spreadsheets for values that are, point for point, the output of a
fixed-seed random-number generator. A hit means the plotted or tabulated numbers were produced
by a seeded generator call (NumPy, Python `random`, R, MATLAB, Stata, SPSS, Excel VBA or the
Excel Analysis ToolPak) rather than measured, which is strong evidence of simulated data presented as
real.

The method generalises the PubPeer analysis of Wang et al., *Nature Biomedical Engineering*
2026 (doi 10.1038/s41551-026-01666-y), where the "individual participant" dots in Fig. 5 were
shown to be `np.random.seed(42)` draws and the Fig. 6b probabilities were `RandomState(123)`
draws. That analysis replayed one guessed program. This tool is hypothesis-free: it searches
every point cloud or numeric column against precomputed streams of 1,105 seeds for 18
generators (the table under "Generators indexed").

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
   number of them sits in a word-shifted stream, which is indexed too. That makes 6 streams
   per seed for NumPy legacy (46 stream types over all generators, 29 of them in the main
   index), not every possible program. Code that reseeds inside a loop produces the same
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
| MATLAB `rng(seed)` (twister) | `rand`: the NumPy legacy uniform stream (identical numbers). `randn`: from a MATLAB export | MATLAB maps `rng(0)`, `rng('default')` and a fresh session to MT seed 5489, which is indexed. `randn` uses MATLAB's unpublished ziggurat, so its streams are exported once with `scripts/matlab_export_randn.m` (seed list from `rngdetect matlab-seeds`) into `~/.cache/rngdetect/matlab_export/` (or `RNGDETECT_MATLAB_EXPORT`) and checked with `rngdetect matlab-check`; without the export the spec is skipped at build time. `randi` is `ceil(k*rand)` and `randperm` the sort order of `rand`, so both draw from the `rand` stream |
| MATLAB legacy generators: `rand('state', s)` / `randn('state', s)` (`matlab_v5`, the default up to R2006b) and `rand('seed', s)` / `randn('seed', s)` (`matlab_v4`) | uniform and normal, from the same MATLAB export | `rand` and `randn` are seeded separately. State 0 is what a fresh R2006b-or-earlier session starts from. Skipped at build time without the export |
| Stata `set seed s` (Stata 14+: mt64; Stata 13 and earlier: kiss32) | `runiform()` / `uniform()` and `invnormal(runiform())`, generated natively. `rnormal()`: from a Stata export | Both generators are reimplemented from Stata's manuals and reproduce every reference value printed there (mt64 is the reference MT19937-64 `init_genrand64`; kiss32 discards 100 draws after `set seed`). The launch seed 123456789 (a fresh session) is indexed. `rnormal()` uses an undocumented rectangle-wedge-tail method, so its streams must be exported once with `scripts/stata_export_rnormal.do` (seed list from `rngdetect stata-seeds`) into `~/.cache/rngdetect/stata_export/`; until then those specs are skipped |
| VBA `Rnd` (Excel/Access/Word macros, VB6, VBScript): `Rnd -1: Randomize s`, `Randomize s` in a fresh session, `Rnd(-s)`, and no seeding at all (every fresh session) | `a + (b-a)*Rnd` and `NORM.S.INV(Rnd)` (`WorksheetFunction.Norm_S_Inv`), generated natively | The 24-bit LCG of Microsoft KB 231847; reproduces VBA's published fresh-session values (0.7055475, 0.533424, …) and `Rnd(-1)` = 0.224007. `Randomize` is reverse-engineered and matches Wine's VBScript runtime bit for bit on nine seeds (`tests/test_vba.py`); not yet checked against Excel itself. Seeds that `Randomize` hashes to the same state are indexed once, the unseeded stream once. `NORM.S.INV(0)` (Excel `#NUM!`) is NaN in the index |
| Excel Analysis ToolPak, Data Analysis > Random Number Generation with a Random Seed: `atp_win` (Excel for Windows) and `atp_mac` (Excel for Mac) | Uniform and Normal, generated natively | The tool is the C library's `srand(seed)` then `rand()/RAND_MAX` per cell, read from the disassembly of the Mac add-in (Excel 16.116). Windows: Microsoft's `rand()` (`x <- 214013x + 2531011`, 15 bits out), so every uniform is k/32767; seeds above 32767 are not indexed. Mac: Apple's `rand()` (`x <- 16807x mod 2^31-1`). Normal is not `NORM.S.INV`: a bisection against the Abramowitz-Stegun 26.2.17 CDF to 3e-7, reproduced as such (variant `bisect`). The Windows variant is inferred (same source, Microsoft's `rand()`), and neither has been compared with numbers produced by Excel. Unseeded runs, the fill order across several variables and the dialog's other distributions are not covered (`rngdetect/generators/atp.py`) |
| SPSS `SET SEED` (`spss_mc`, the old default generator) and `SET RNG=MT MTINDEX` (`spss_mt`) | `spss_mc`: `RV.UNIFORM` and `RV.NORMAL`. `spss_mt`: `RV.NORMAL` (its uniform is the NumPy legacy uniform stream) | Not reimplemented: indexed from an SPSS export (`scripts/spss_export_streams.sps`, 41 seeds), in the separate `index_spss` |

Seeds: 0 to 1023 plus the ones people type (42, 123, 1234, 12345, years 1990 to 2030, 31415,
666, 777, 999, 9999, 2^31−1, 5489 (MT19937's default seed: MATLAB's default state), 123456789 (Stata's launch seed), 2000000 (SPSS's default `SET SEED`/`SET MTINDEX`), ...). See `rngdetect/generators/seeds.py`.

Programs that repeat a fixed seed when none is set (a fresh session or run gives the same numbers):

| Program | Default | Covered |
|---|---|---|
| Stata | 123456789 at every launch | yes, both generators; hits note "also a fresh Stata session" |
| SPSS | `SET SEED` / `SET MTINDEX` 2000000 | yes for the 41 exported seeds, with `--index ~/.cache/rngdetect/index_spss` (`scripts/spss_export_streams.sps`) |
| MATLAB | seed 0, which MATLAB maps to MT19937 seed 5489 | yes: `rand` natively, `randn` from the export |
| MATLAB R2006b and earlier | `rand`/`randn` v5 generators at state 0 | with the export (`matlab_v5`, seed 0) |
| Excel VBA `Rnd` without `Randomize` | state 327680 at session start | yes (`vba_fresh`) |
| WinBUGS | fixed starting seed | no: generator not reimplemented |
| Simulink random blocks | seed 0; Band-Limited White Noise 23341; reset at each simulation start | no: generator not reimplemented |
| Mplus | `SEED`, `STSEED`, `BSEED` all 0 | no: generator undocumented |

The main index on this machine was built with the MATLAB export (R2026b), so MATLAB `randn` and both legacy generators are covered. Stata `rnormal()` is not: it still needs the Stata export.

Deferred: Stata `rnormal()` (until `scripts/stata_export_rnormal.do` has been run; `RNGDETECT_STATA_EXPORT` or `~/.cache/rngdetect/stata_export/`), Excel `RAND()`/`RANDARRAY()` (cannot be seeded), the Analysis ToolPak's Random Number Generation with a blank seed and its non-normal, non-uniform distributions, WinBUGS, Simulink random blocks and Mplus (each starts from a fixed seed by default, so worth indexing if its generator becomes reproducible), Box–Muller normals in VBA, SPSS (its generators are undocumented; `scripts/spss_export_streams.sps` exports streams, starting with the 2000000 default and a fresh session), Octave, Julia, torch/jax, integer draws
(`randint`; MATLAB `randi`/`randperm` are in the export for when this lands), and other families (exponential, gamma, binomial).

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
program's generators (`config.NATIVE_GENERATORS`: `.dta` → Stata, `.rds`/`.rdata`/`.rda` → R,
`.mat` → MATLAB, Excel files → the ToolPak, `.sav`/`.zsav`/`.por` → SPSS and NumPy legacy uniform, which is SPSS's
Mersenne Twister), at every seed.
- It only runs for generators that are in the loaded index. The main index holds no ToolPak or SPSS
  streams, so Excel files get the pass only with `--index ~/.cache/rngdetect/index_atp`. SPSS files get
  it against the NumPy legacy uniform stream under the main index, and against SPSS's own
  generators only with `index_spss`.
- VBA is opt-in (`config.OPT_IN_GENERATORS`): left out of default index builds and of this pass.
  The VBA screen found nothing in 19,556 spreadsheet articles (15.3 M sequences, all VBA streams,
  including the unseeded session) where the main index found 88 papers in the same 110k-article
  set, so it was stopped on 2026-11-17 at 4,890 of 30,492 units (`runs/vba_screen/run`, resumable).
- The smaller search lowers the bar by log2(all streams / native streams), less one bit for
  testing a second family. Under the main index that is about 1.9 bits for Stata, 2.3 for R and
  1 for MATLAB, under one extra data point.
- The larger gain is coverage: without `--deep`, rounded and order-free columns are otherwise
  checked only against the shortlist seeds.
- On the CPU without `--deep`, order-free matching in this pass covers the first 4,000 draws of
  each stream, and the correlation scan for rounded columns stops after 120 s per file (it costs
  13–74 s per column); later columns still get the fingerprint lookup and the order-free match.
  With `--gpu` or `--deep` there is no such limit.
- Every file is still checked against every generator. An ordered hit from this pass ends the
  search for that column; an order-free hit does not, so the later ordered and trend passes can
  still find a stronger match.
- Hits from this pass carry `extra.native_tier`, and their excess bits are measured against the
  smaller native search.
- The corpus runners (`europepmc`, `pmc-sheets`, `fileset`, `pmc-pdfs`) already scan every stream and do not
  run it.

- **Tier 1**: ordered, trend-plus-noise or paired match on a data axis, n ≥ 20, at least 30 bits beyond the search size.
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
  PDF). XML and HTML end in `jats_tables.grid_sequences` and PDF columns use the same
  `parse_cell`, so cell parsing matches the Europe
  PMC screen (leading number, ±, CI, %, unicode minus, scientific notation and `× 10^-5`,
  decimal commas, double-encoding repair; a numeric superscript is a footnote mark, not a digit).
  - **XML:** every JATS `<table-wrap>`, plus Elsevier `ce:table` CALS tables.
  - **HTML:** every `<table>`.
  - **PDF:** numeric columns are rebuilt from the page's words. Numbers that share a centre
    or a right edge within 2.5 pt form a column, which breaks at vertical gaps over 2.6 line
    pitches. Runs of 8 or more values are kept, and monotone runs (line and page numbers,
    axis ticks) are dropped.
  - PyMuPDF's `find_tables` was tried and dropped. Its line strategy needs ruled tables, and
    its text strategy turned whole two-column pages into one grid.
  - Checked on PMC4106113 Table 2: the XML and the PDF give the same two tier-1 hits.
- **Word tables** (`docx_tables.py`): `.docx` with python-docx, `.doc` converted first with
  LibreOffice (`soffice`). A merged cell is read once, at its first position.
- **SVG** (`svg.py`): `<use>`, `<circle>`, `<rect>`, `<path>` in document order with transforms.
- **Raster** (`raster.py`, PNG/JPG/TIFF/BMP/WebP, and the first frame of a GIF; images over 50
  megapixels are skipped and counted as `images_skipped.too_many_pixels`): blob detection with distance-transform splitting of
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
    1 to 9, or a letter outside `oO0QDCceaunvVxXsSzZ`). Rows of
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
- **Tabular** (`tabular.py`): every numeric column and, for wide sheets (8 or more columns),
  every numeric row; precision inferred from the number of decimals of the values.
  - Spreadsheets and text: xlsx, xlsm, xlsb (calamine), xls, csv, tsv, txt. A file named `.xls`
    that is really tab-separated text or HTML is read as what it is.
  - Text files: the separator is tab, semicolon or bar when most lines hold the same number of
    them, otherwise the most frequent of those and the comma. UTF-8, UTF-16 and cp1252 are read.
  - Text cells may use a unicode minus, a trailing `%`, thousands separators (`1,234.5`) or a
    decimal comma (`0,85`). `1,234` alone is read as 1234 unless other cells of the column show
    decimal commas.
  - Limits: the first 100,000 rows of a sheet (`config.SHEET_MAX_ROWS`; text files are read only
    that far) and 2,000 row sequences per file (`config.ROW_SEQS_PER_FILE`; the rest are counted
    in the result's `rows_skipped`).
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
    and devices, anything past the caps (512 MB per member, 2 GB and 5,000 members per archive
    level), and members their reader could not open (`reader failed`).

Adding a channel (HTML figures, PPTX charts, Plotly JSON) is one module plus a registry entry.

## Commands

```bash
pip install --break-system-packages --user -e .
rngdetect build-index --jobs 12          # once; the main index is 11.6 GB in ~/.cache/rngdetect/index
rngdetect extract paper.pdf              # list the sequences an input yields
rngdetect screen paper.pdf               # screen one file, print hits
rngdetect screen folder/ --out runs/x --jobs 16   # corpus run, one JSON per file, resumable
rngdetect summary runs/x --csv runs/x.csv         # ranked table
rngdetect verify runs/x/paper.pdf.<hash>.json --table   # outline of the generating calls + point-by-point table
```

Run it as `rngdetect` or `python -m rngdetect.cli` (there is no `python -m rngdetect`).

- `build-index` with no options builds every generator except the opt-in ones (VBA) into one index. The indexes on this
  machine are split: the main one was built with
  `--generators numpy_,python_random,r_mt,matlab,stata_`, VBA with
  `--generators vba_ --out ~/.cache/rngdetect/index_vba` and the ToolPak with
  `--generators atp_ --out ~/.cache/rngdetect/index_atp`. `--decoy` builds the same stream types
  from random seeds nobody types (`index_decoy`), `--max-seed` and `--length` change the seed
  range and stream length.
- `screen --index DIR` screens against another index, `--margin-bits` changes the 10-bit margin,
  `--matchers` selects passes, `--nice` the niceness.
- Result files are named `<file name>.<8 hex digits of the path's hash>.json`, so two files with
  the same name in different folders do not collide.
- A file gets 600 s. On a timeout during matching the result keeps the hits found so far and its
  `error` says so.
- Set `RNGDETECT_INDEX` to put the index elsewhere, and `RNGDETECT_MATLAB_EXPORT`,
  `RNGDETECT_STATA_EXPORT` and `RNGDETECT_SPSS_EXPORT` for the three export folders.
- `RNGDETECT_CHILD_MEM_GB` (default 3) caps the memory one file's parse may add in the corpus
  runners. `RNGDETECT_PDF_BUCKET` replaces the PMC bucket address for `pmc-pdfs` (tests).
- Optional programs: `Rscript` (R streams at build time), `unrar` and `7z` (archives), `soffice`
  (`.doc`), `tesseract` (text rejection in raster figures), `octave` (replay kit check).

Corpus runs default to half the CPUs at niceness 10, with one math thread per worker, so the
machine stays usable. `rngdetect coverage runs/x` reports what fraction of files offer usable
vector, raster or tabular input: a usable raster point cloud is a plausible marker family with
at least 30 points; a usable vector sequence has at least 20.

### GPU

`--gpu` moves the dense scans to a CUDA GPU through PyTorch: the order-free window-moment
pre-screen, the sliding correlation for coarse columns, and the trend and paired passes. The GPU only proposes candidates.
Every candidate is verified exactly, in float64 on the CPU, by the same code as the CPU path,
and the tests check that both backends return identical hits.

| 4 test files (2 raster-heavy papers, Fig. 6b, coarse csv) | time |
|---|---|
| CPU, shortlist seeds | 66.7 s |
| `--gpu`, shortlist seeds | 6.4 s |
| `--gpu --deep`, all seeds | about 25 times the `--gpu` time |

(Timed on the earlier 26,489-stream index.)

`--deep` extends order-free, coarse, trend (on the CPU) and paired matching from the 32
shortlist seeds to every indexed seed. It is impractical on the CPU (minutes per cluster) and
usable on the GPU. A `--gpu` worker keeps a float32 copy of every stream resident for the trend
pass (about 2 GB of GPU memory with the main index), so run it with few workers, for example
`--jobs 4`. GPU workers start with `spawn`, since CUDA does not survive `fork`.

The main index holds 32,038 streams of 16,000 draws (29 stream types × 1,105 seeds; R and Stata
take the 1,104 seeds below 2^31), with 469 million fingerprints in one sorted shard per stream
type. Sharding bounds the build's memory and lets a new generator be added as a shard. Two more
indexes are kept apart and used with `--index`:
- `index_vba`: 6,630 streams (1,105 seeds × 3 seeding modes, minus `Rnd(-0)`, plus the one
  unseeded stream, each uniform and `NORM.S.INV`), 2.4 GB.
- `index_atp`: 4,380 streams (Windows seeds up to 32767 only), 1.6 GB.
- `index_spss`: 123 streams (`--generators spss_ --out ~/.cache/rngdetect/index_spss`): MC uniform and
  normal and MT normal for the 41 seeds of the SPSS 32 export in `~/.cache/rngdetect/spss_export`
  (`rngdetect/generators/spss.py`).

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
- **Output** (under `--out`):
  - `run.json`: the run's settings, index and code version.
  - `tables/<shard>.jsonl`: hits, each with `context` giving the pmcid, table, column and rows.
  - `tables/<shard>.stats.json`: counts per shard. `verify_errors` counts sequences whose
    verification raised, and `verify_error_first` keeps the first such error.
  - `tables/<shard>.done`: marks a finished shard, so a rerun resumes.
  - `manifest/<shard>.jsonl`: supplement and PDF links per article, for the spreadsheet and PDF
    phases.
- **Failures that stop a run** (finished units are kept; run the same command again to resume):
  - A CUDA fault: the CLI exits with status 75, which the systemd units restart on
    (`RestartForceExitStatus=75`). A unit that faults the GPU twice is then screened
    without the coarse scan.
  - A worker process killed from outside (earlyoom, the OOM killer): the run stops with
    `WorkerLost` instead of waiting for a result that will never come.
- **Low memory does not stop a run.** Below 12 GB available no new unit is queued while others
  are in flight; below 8 GB the run waits, holding no unit, until memory is back.
  `scripts/mem_watchdog.sh` stops the units below 7 GB.
- A unit's stats also carry `coarse_dropped` (coarse columns given no correlation scan because
  far too many windows passed their threshold) and `coarse_scans_cut` when either happened.
- `--cpu` runs without the GPU: fingerprint matching only, no coarse scan. `--max-articles` and
  `--shards` are for quick tests.
- **Checks**:
  - `benchmark/plant_jats.py` appends synthetic articles with seeded table columns to a real
    shard. All 6 are recovered at the corpus margin (NumPy legacy normal and uniform, Python
    `random.gauss` as `mean ± SD` cells, `default_rng`, and a 12-value column), with no hits
    among the 300 real articles.
  - The decoy index measures the chance-hit rate on real shards.

### Supplementary spreadsheets, file sets and article PDFs

Three more runners send other inputs through the same three-stage pipeline (`corpus/europepmc.py`
`run_units`), with the same resume, stop and restart behaviour:

- `rngdetect pmc-sheets --out RUN [--pmcids LIST]` screens the supplementary spreadsheets
  (xlsx, xlsm, xls, csv, tsv) of the shared PMC Open Access mirror, by default
  `/media/dan/24tb/corpora/pmc_oa`, which is only read.
  - One unit is a few articles of one four-digit shard folder; results are in
    `RUN/sheets/<unit>.jsonl|.stats.json|.done`.
  - Margin 36 bits. Each file is read in a forked child with a time limit (`--file-timeout`,
    120 s), so a parser crash or hang costs that file only; a workbook whose reader crashes is
    retried with calamine.
  - Caps, all counted in the unit's stats: 100,000 rows per sheet, 2,000 row sequences per file,
    40,000 sequences and 4 million values per unit, and the first 20,000 values of a column.
- `rngdetect fileset ROOT [ROOT ...] --out RUN` screens the data and table files of a folder of
  paper folders (an author set): spreadsheets and data files, tables in XML, HTML, Word and PDF
  text, and vector plot markers. One unit per file, in `RUN/files/`.
  - Margin 30 bits (10 + log2 of a million sequences). The same caps as `pmc-sheets`.
  - Ordered data only: raster plots and sorted values stay with `rngdetect screen`.
  - `scripts/set_prepare.py PROJECT WORK_DIR` inventories a set and extracts its archives into
    `WORK_DIR/archives/` (a second ROOT); `scripts/set_report.py` builds the per-paper report.
  - `--ext sav,docx` narrows the file types; `--min-bytes`/`--max-bytes` pick a size tier (run big
    files with fewer `--jobs`); `--cache-list` reuses the folder walk between tiers and restarts.
- `rngdetect pmc-pdfs --out RUN [--fraction F | --pmcids LIST]` streams article PDFs from the
  public `pmc-oa-opendata` bucket and screens their vector plot markers and text tables. One unit
  is 25 articles (`--unit-articles`), in `RUN/pdfs/`.
  - The article list is the latest version of each PMCID in the mirror's bucket inventory. A
    fraction is chosen by a hash of the PMCID, so a pilot is a fixed set that a larger run
    contains. The list and its selection are kept in `RUN/articles.txt` and `articles.json`; a
    run folder is not reused for a different selection.
  - Each PDF is MD5-checked, parsed in a forked child, and deleted after its unit, except the
    PDFs of articles with tier 1-2 hits, which are kept in `RUN/hit_pdfs/`.
  - `--fetch-threads` (default 8) sets the downloads at once per worker. `--metadata` says where
    each article's record with its PDF link is read: `auto` (default: the mirror's copy, the
    bucket while the mirror disk is slow), `mirror` or `bucket`.
  - Margin 36 bits. PDFs over 100 MB and historical OCR scans are skipped and counted.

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
- Article context comes from `RUN/review_context.json` (`--context`; not written by `rngdetect`
  itself, and the page is built without it when the file is absent).
- Verdicts are saved in the browser:
  - Shortcuts: `1`–`5` set a verdict, `j`/`k` move, `n` jumps to the next unreviewed article.
  - Export them to CSV, and import that CSV to restore them.
- For localhost access, `.claude/launch.json` defines a `reviewer` static server (port 8765).

Each confirmed case is written up as its own git repository (published values, replay
scripts, checks, write-up), which does not depend on `rngdetect`.
- **Location:** inside the case's paper folder, named after the case. For example,
  `forensic_metascience_papers/rng_europepmc_screen/10.1155--2014--198015/BioMed-Research-International-2014-PMC4106113-10.1155--2014--198015-liver-volumes/`.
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
    export-workbench runs/cerebrolysin_final <papers>/cerebrolysin_papers --only-known-papers --push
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

### Europe PMC and spreadsheet hits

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
  each paper's category to its rows' notes; `--corpus` and `--jobs` set the shard folder and the
  number of shard readers.
- A paper that was moved into a group folder of the project (`likely_innocent/<slug>`) is updated
  where it is, and is still pushed under the project's name.
- Needs the toolkit and `jsonschema` importable, and for `europepmc` runs the sibling checkout
  `europePMC_screening_system` (its shard reader), which `rngdetect europepmc` and
  `review-tables` need too.

`scripts/auto_export.py` follows running spreadsheet, file-set and PDF screens (`--file-runs`,
`--pdf-runs`; `--merge-into` adds PDF hits to a folder the main project already holds) and exports each newly positive
article this way. An article whose export fails is logged, recorded in the state file under
`failed` and retried when its hits change; the others are still exported.

## Scripts

| script | purpose |
|---|---|
| `matlab_export_randn.m`, `stata_export_rnormal.do`, `spss_export_streams.sps` (written by `make_spss_export.py`) | one-off stream exports run inside MATLAB, Stata and SPSS. Nothing reads the Stata `runiform_check.csv` yet; the SPSS files are read by `generators/spss.py` |
| `set_prepare.py`, `set_report.py` | prepare and report an author-set screen (`fileset`) |
| `pmc_sheets_batch_sample.py`, `pmc_sheets_ready.py` | pick and list articles for the spreadsheet screen |
| `auto_export.py`, `fetch_pmc_pdfs.py` | follow a screen into the review project; fetch article PDFs from the PMC Open Access bucket |
| `triage_extract.py`, `check_repo.py`, `backfill_repo_kits.py`, `run_repo_agents.py` | reproduction repos: triage context, the QA gate, copying replay kits into existing repos, and the driver that runs the triage and repo agents (`docs/reproduction_repo_rollout.md`) |
| `fix_recipes.py`, `fix_repo_identity.py`, `add_important.py` | one-off repairs across the reproduction repos: complete Finding programs, commit identity, the Important section |
| `author_overlap.py`, `site_candidates.py` | reports over a project's paper folders: shared authors, and candidates for the public findings site |
| `build_testset.py`, `fetch_nature_oa.py`, `check_fetched.py`, `screen_testset_guarded.sh` | the 2,000-paper test set (`MATCHERS`, `OUTROOT` select a pass) |
| `mem_watchdog.sh` | stops screening units when memory runs low |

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
through PDF, SVG, PNG, xlsx and csv, and the end-to-end screen and report. Further files cover
the Stata, VBA and ToolPak generators, the MATLAB export, the file-type tier, trend and paired
matching, each reader (Word, archives, R/SPSS/Stata files, full-text tables), the four corpus
runners, the workbench exports, replay kits, and the regressions from the 2026-11 code review
(`tests/test_review_fixes.py`).

The benchmark (`benchmark/make_positives.py` defines 26 cases; the table groups them; last run
before the MATLAB and native-tier changes, when all were as expected):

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
- Rounded columns are only scanned against the shortlist seeds by default (`--deep` scans all),
  except in data files with a native generator (the file-type tier above).
- In tables, a single `1,234` is read as a thousands separator. Space-grouped numbers written
  with ordinary spaces (`1 234`) are read as their first group.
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
