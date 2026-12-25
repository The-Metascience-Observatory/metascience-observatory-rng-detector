# Method

How `rngdetect` matches values to generator streams, how it decides a match is real, and what the GPU does. The [README](../README.md) has the short version.

## Matching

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
   rounded to two decimals) cannot be fingerprinted, so they get a correlation scan over the
   shortlist seeds instead. The scan aligns the column's leading 200 or fewer values, and
   windows of 12 to 32 values every half window (at most 24 windows, further apart on longer
   columns). The width is the shortest block that could pass the margin at the column's
   precision, so a block of about 1.5 windows (18 precise values, 48 coarse ones) is found
   wherever it starts in the column. A column takes the precision of its finest cells; a run of 20 or more cells written
   with fewer decimals (whole numbers under three-decimal values), or a shorter run that makes up
   at least half the column (the data above an `=AVERAGE` cell), is also matched on its own, at
   its own precision, and its hits carry `extra.block_precision`. The corpus screens' fused GPU
   scan does both as well, on columns but not on rows, over every indexed stream; it aligns the
   leading 64 values instead of 200, and its GPU stage takes about 3 times as long as with
   leading values only.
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
   This pass found a published JPEG scatter of overlapping cross markers at seed 42 in both of its groups
   (a case known in advance). Raster figures are read only with `--raster` since 0.6.0.

## Acceptance rule and evidence tiers

A match is accepted only if it is surprising relative to the search that found it. Under the
null, each point of a misaligned window lands within the residual tolerance with probability
about 2·tol / (sd·√(2π)), so a block of n points carries (n − 2)·log2(1/p) bits of evidence.
For order-free matches, only half the points count and the scale is the mean spacing, which
is conservative. The search size is streams × offsets × start positions. A match must exceed
log2(search size) by 10 bits, so fewer than 1 in 1,000 such searches would produce one by
chance. This rule adapts by itself: rounded spreadsheet columns need more points than PDF
coordinates, and a short block found against the whole index needs more points than one
found under a seed already known from the same page.

### Tiers

- **Tier 1**: ordered, trend-plus-noise or paired match on a data axis, n ≥ 20, at least 30 bits beyond the search size.
- **Tier 2**: other ordered matches, or an order-free match with at least 20 excess bits.
- **Tier 3**: jitter-axis match (benign seed disclosure), or a weaker order-free match.

Independent blocks from one seed on one page corroborate each other: two or more data-axis
hits at different stream positions lift each other to at least tier 2, and to tier 1 when
their combined excess evidence reaches 60 bits. Raster hits are capped at tier 2.

Every hit carries the generator, seed, stream position, affine parameters, residuals, the
excess bits and the implied expected number of chance matches (log10), the observed and
generated values, and a reproduction snippet.

## File-type pass

`screen` only. A data file saved by a program gets an extra pass against only that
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
  set, so VBA is not screened by default.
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
- The corpus runners (`europepmc`, `pmc-sheets`, `fileset`, `pmc-pdfs`, `arxiv-src`) already scan every stream and do not
  run it.

## GPU and index layout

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
shortlist seeds (`config.SHORTLIST_SEEDS`) to every indexed seed. It is impractical on the CPU (minutes per cluster) and
usable on the GPU. A `--gpu` worker keeps a float32 copy of every stream resident for the trend
pass (about 2 GB of GPU memory with the main index), so run it with few workers, for example
`--jobs 4`. GPU workers start with `spawn`, since CUDA does not survive `fork`.

The reference main index (built with `--generators numpy_,python_random,r_mt,matlab,stata_` and the
MATLAB export) holds 34,246 streams of 16,000 draws (31 stream types × 1,105 seeds; R and Stata
take the 1,104 seeds below 2^31; the two Stata `rnormal()` types come from the Stata 19 export
of 2026-12-14), with 502 million fingerprints in one sorted shard per stream
type. Sharding bounds the build's memory and lets a new generator be added as a shard. Three more
indexes are kept apart and used with `--index`:
- `index_vba`: 6,630 streams (1,105 seeds × 3 seeding modes, minus `Rnd(-0)`, plus the one
  unseeded stream, each uniform and `NORM.S.INV`), 2.4 GB.
- `index_atp`: 4,380 streams (Windows seeds up to 32767 only), 1.6 GB.
- `index_spss`: 123 streams (`--generators spss_ --out ~/.cache/rngdetect/index_spss`): MC uniform and
  normal and MT normal for the 41 seeds of the SPSS 32 export in `~/.cache/rngdetect/spss_export`
  (`rngdetect/generators/spss.py`).

## Benchmark

`benchmark/make_positives.py` writes 26 synthetic cases with known seeds, and
`benchmark/run_benchmark.py` screens them against the main index (about 10 minutes on the CPU).
The table groups them. Last run 2026-12-08: all 26 as expected.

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
| JPEG scatter of overlapping 'x' markers in two colours (seed 42) | tier 2, kind `paired` |
| the same JPEG layout from a seed outside the index | no hit |
