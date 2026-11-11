# PMC13274890: the S1 File dataset (137 goats)

**Paper.** Culhe D. T., Matola M. F., Muatareque E., et al. "Phenotypic characterization of
Landim and Pafúri goat populations in Southern Mozambique based on morpho-structural traits and
zoometric indices." *PLOS One* 2026; 21(6): e0331271, published 17 June 2026.
[doi:10.1371/journal.pone.0331271](https://doi.org/10.1371/journal.pone.0331271) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13274890).

**Dataset.** The S1 File (`pone.0331271.s001.xlsx`) is described as "the raw data used for the
analysis of qualitative morphological traits, morphometric measurements, and calculated zoometric
indices of the goats included in the study". The Data Availability statement says "All relevant
data are within the manuscript and its Supporting Information files".

According to the Methods, the dataset covers 77 Landim and 60 Pafúri goats at the Chobela Research
Station (131 females, 6 males). Measurements were "obtained through a linear body measurement using
a standard zoometric measuring tape", and qualitative traits were "recorded through direct visual
inspection". `s1_file.csv` is the dataset's 18 data columns, transcribed from the workbook.

## Finding

The dataset is reproduced exactly, all **1,858 cells**, by NumPy's legacy generator with seed 42:

```python
np.random.seed(42)
for breed, n in (("Landim", 77), ("Pafúri", 60)):
    for mean, sd in TABLE4[breed]:                      # the 7 traits, in column order
        column = np.round(np.random.normal(mean, sd, n), 2)
# then, continuing the same stream, 13 categorical columns-by-breed:
coat = np.random.choice(["Spotted/Mixed", "Brown", "Black", "White"], 77, p=[0.32, 0.29, 0.24, 0.15])
...                                                      # full list in replay.py
```

- **Measurements: 959 of 959 cells.** All seven morphometric columns of both breeds are
  reproduced to 2 decimals: head length, head width, ear length, horn length, withers height,
  thoracic perimeter and body length.
  - Each column is `normal(mean, sd, n)`. The `(mean, sd)` pairs are the female "mean ± SD"
    values printed in the paper's **Table 4**. For example, Landim head length is 17.3 ± 0.65 and
    Pafúri body length is 67.1 ± 6.11.
  - The 14 columns are consecutive blocks of one stream: Landim takes draws 0–538 and Pafúri
    draws 539–958, in spreadsheet column order.
- **Qualitative traits: 899 of 899 cells.** These are coat colour, facial profile, beard, horn
  shape, horn orientation, hair type and apparent weight.
  - Every column that varies within a breed is a `np.random.choice(..., p=...)` block drawn from
    the same stream immediately after the measurements, contiguous from draw 0 to 898.
  - For 11 of the 13 blocks, **p equals the percentages printed in the paper's Table 3**. Examples:
    Landim horn orientation 36.8 / 36.8 / 26.3%, Pafúri beard present 36.7%, Landim hair type
    70 / 25 / 5%, Pafúri apparent weight 38 / 47 / 15%.
  - Each of these 16 published cut-points falls inside the narrow interval the data allow; the
    widest interval is 0.07 and most are under 0.02.
  - For coat colour, p is inferred (see *Not explained*).
- **Columns that take no draws.** Ear type and Pafúri facial profile are constant within each
  breed. In Sex, the males are the last three animals of each breed (L075–L077, P058–P060).

Run `python replay.py` (NumPy only), or `Rscript replay.R` (base R). Either one regenerates every
cell and exits non-zero on any mismatch; `replay.py` also writes `compare.csv`:

    numeric: 959 of 959 cells reproduced
    categorical: 899 of 899 cells reproduced

### Published vs generated, first and last animals of each breed

| Animal | Head length | Head width | Ear length | Horn length | Withers height | Thoracic perimeter | Body length |
|---|---|---|---|---|---|---|---|
| L001 published | 17.62 | 10.93 | 13.25 | 19.38 | 59.36 | 67.09 | 66.09 |
| L001 generated | 17.62 | 10.93 | 13.25 | 19.38 | 59.36 | 67.09 | 66.09 |
| L077 published | 17.36 | 11.23 | 12.72 | 18.71 | 57.79 | 66.94 | 69.04 |
| L077 generated | 17.36 | 11.23 | 12.72 | 18.71 | 57.79 | 66.94 | 69.04 |
| P001 published | 16.97 | 11.42 | 13.13 | 18.95 | 59.53 | 66.71 | 62.11 |
| P001 generated | 16.97 | 11.42 | 13.13 | 18.95 | 59.53 | 66.71 | 62.11 |
| P060 published | 17.07 | 11.32 | 13.02 | 18.94 | 60.13 | 69.94 | 70.58 |
| P060 generated | 17.07 | 11.32 | 13.02 | 18.94 | 60.13 | 69.94 | 70.58 |

`compare.csv` has all 1,858 pairs.

## Supporting observations (`python checks.py`)

1. **Table 4 reports the generator's parameters, not the dataset's statistics.**
   - Table 4 prints the same mean ± SD as the parameters of the normal draws. The dataset's own
     female means and SDs differ from them.
   - Example: Landim withers height is 58.7 ± 1.20 in Table 4, against 58.85 ± 0.99 in the data.
   - A summary computed from the data would match the data. These numbers match the recipe
     instead, which points to the table coming first and the dataset being generated from it.
2. **The published p-values do not follow from the dataset.**
   - Table 4 reports p = 0.856–0.972 for every trait.
   - A one-way ANOVA on the dataset's females gives p = 0.001 for thoracic perimeter,
     0.062 for head width, and 0.16–0.78 for the rest.
3. **Table 2's coat-colour counts disagree with the dataset.**
   - Landim, Table 2: black 18, brown 21, white 12, spotted 19.
   - Landim, dataset: black 21, brown 21, white 6, spotted 29.
   - Pafúri differs too (white: 10 in the table, 14 in the data).
4. **The zoometric indices use head measurements in place of body measurements.**
   - Table 1 and the workbook compute the "Pelvic Index" as (HW / HL) × 100, which is the same
     formula as the Cephalic Index, so the two columns are identical.
   - Two more indices use head width or head length where an established index measures the
     body:
     - the dactyl-thoracic index uses head width in place of cannon circumference;
     - the transverse and longitudinal pelvic indices use head width and head length in place of
       rump width and rump length.
   - No cannon or rump measurement appears in the Methods or the dataset.
5. **The paper says the analysis was done in R, but R's own generators do not produce the data.**
   The Methods say RStudio 2023.06.1 with `aov()` and `car::leveneTest()`. See the next section.

## Can R reproduce it?

**Not through ordinary R code.** `r_native_search.R` tries `set.seed(seed); rnorm(...)` under
every one of R's uniform generators (7) and normal methods (5), for seed 42 and seeds 0–100. It
searches every offset in the first 3,000 draws for the first column generated (Landim head
length, `normal(17.3, 0.65)`, 77 values). The best match is **6 of 77** values, which is chance
level. R 4.3.3 was tested.

**Only by rebuilding NumPy's stream by hand.** `replay.R` regenerates all 1,858 cells in base R
(run `Rscript replay.R`). It has to imitate NumPy at every step:
1. **Seeding.** NumPy's `np.random.seed(42)` seeds the same Mersenne Twister that R uses, but
   through `init_genrand(42)`. R's `set.seed(42)` scrambles the seed first. The script computes
   NumPy's state and writes it into `.Random.seed`.
2. **Uniforms.** R's `runif()` returns one 32-bit Mersenne Twister output per draw. NumPy
   combines two outputs into one 53-bit double, and the script does the same.
3. **Normals.** NumPy's legacy `normal()` is the polar Box–Muller method, which caches its second
   value. R's `"Box-Muller"` normal kind is a different algorithm, so the script implements
   NumPy's.
4. **Categories.** `np.random.choice(..., p=)` becomes `findInterval()` on the cumulative
   probabilities.

So the stream is NumPy's legacy `RandomState`: Python with `np.random.seed(42)`, a tool built on
it, or a deliberate reimplementation such as `replay.R`. The data could have been generated in
Python and analysed in R. The language mismatch is not evidence on its own; the evidence is the
reproduction.

## Not explained

- **Coat colour.** Neither breed's coat-colour column is reproduced by the Table 2 percentages
  as printed. `replay.py` uses the roundest probabilities the data allow: Landim
  0.32 / 0.29 / 0.24 / 0.15, Pafúri 0.30 / 0.30 / 0.20 / 0.20. Those match some of Table 2's
  percentages (Landim black 24.0; Pafúri brown 30.0 and black 20.0), but not all of them.
- **The order of the categorical blocks.** The blocks take draws in this order: Landim coat,
  Pafúri coat, Landim facial profile, Pafúri beard, Landim beard, then Landim horn shape and
  orientation, Pafúri horn shape and orientation, hair type and apparent weight. That is not a
  simple loop over columns, and the script lists it explicitly.
- **Table 3 traits that are not in the dataset.** Head size and shape, horn size, ear size and
  position, dorsal line and limb type appear only as percentages in Table 3. The S1 File has no
  per-animal data for them.
- **Table 5.** The zoometric index means by sex in Table 5 have not yet been compared with the
  dataset's index columns.

## How it was found

The `rngdetect` screen of supplementary spreadsheets in the PMC Open Access corpus flagged it
(phase 2 pilot, run `runs/pmc_sheets_pilot`, 2026-11-09).
- It reported 14 tier-1 hits, one per morphometric column per breed, all `np.random.seed(42)`
  `normal`, with up to 576 bits of excess evidence.
- The categorical columns and Table 4/Table 3 parameters were then worked out by hand.

## Status

- The authors and the journal have not been contacted.
- A reproduced dataset shows that the published values equal a generator's output. It does not
  show who produced them or why. The Data Availability statement and the S1 caption present the
  file as the study's raw data, and the Methods describe tape measurements and visual inspection
  of 137 animals.

`sources/` (not committed) holds the S1 workbook and the article's Europe PMC XML for local
reference.
