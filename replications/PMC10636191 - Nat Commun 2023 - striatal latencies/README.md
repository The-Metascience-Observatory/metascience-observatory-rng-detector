# PMC10636191: striatal neuron response latencies (Supplementary Fig. 5g)

**Paper.** Chen A. P. F., Chen L., Shi K. W., Cheng E., Ge S., Xiong Q. "Nigrostriatal dopamine
modulates the striatal-amygdala pathway in auditory fear conditioning." *Nature Communications*
2023; 14: 7231. [doi:10.1038/s41467-023-43066-9](https://doi.org/10.1038/s41467-023-43066-9) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC10636191). SUNY Stony Brook.

**Funding stated.** National Institutes of Health: DC016746 and DC017470 to Q. Xiong; F30
DC018214 to A. P. F. Chen; NS089770, AG046875 and NS104868 to S. Ge. Also a Stony Brook
University internal fund to Q. Xiong.

**Dataset.** The Source Data file (`41467_2023_43066_MOESM4_ESM.xlsx`), sheet `Suppl Fig 5G`,
holds the response latencies plotted in Supplementary Fig. 5g, in three columns: "SNc Indivudal
Neuron", "DA Sensor" and "MSN Invididual Neuron", under the row label "Mean latency (ms)". The
Data Availability statement says "All data are provided in the main text figures or
supplementary data in the Source Data file". `suppl_fig5g.csv` transcribes the sheet.

The Supplementary Information (p. 10) legend for panel g reads: "Comparison of tonal response
latencies from SNc neuronal ROI (n = 58 from 6 mice), DA sensor FOV (n = 6 mice), and auditory
striatal neuronal ROI (n = 188 from 6 mice). Error bars are SEM (Mann-Whitney test; ns, p = 0.18;
**p < 0.0073)." The main text relies on it: the SNc latencies "are not significantly different
from those of striatal DA sensor recording, but significantly shorter than those of striatal
neuronal ROI (Supple. Fig. 5g)".

## Finding

**163 of the 183 MSN latencies** are MATLAB's default random stream, scaled:

```matlab
rng('default')                 % or a fresh MATLAB session (Mersenne Twister, seed 5489)
u   = rand(924, 1);
msn = [1 + 499*u(1:23);        % data rows 0-22
       1 + 149*u(541:564);     % data rows 23-46
       <20 values not identified>
       1 + 149*u(585:616);     % data rows 67-98
       1 + 79*u(841:924)];     % data rows 99-182
```

- Each block is `1 + b*rand` with a round width (499, 149, 79), so the values are uniform on
  1-500, 1-150 and 1-80 ms.
- The blocks come from one stream in order, with gaps of 517 and 224 draws between them. The 20
  rows between the second and third blocks sit exactly where draws 564-583 would fall, but they are
  not an affine map of those draws.
- The match is exact to the precision Excel stores (largest difference 5 × 10⁻¹³ ms).
- The SNc and DA sensor columns are not reproduced by any indexed generator or seed.

Run `python replay.py` (NumPy only), or `octave replay.m` / MATLAB. Either regenerates the 163 cells
and reports them; `replay.py` also writes `compare.csv` and exits non-zero on any mismatch:

    163 of 163 claimed cells reproduced (183 values in the column; 89% claimed).

### Published vs generated, first rows of each block

| data row | published (ms) | generated (ms) | recipe |
|---|---|---|---|
| 0  | 407.547119510196 | 407.5471195101963 | 1 + 499·u₀ |
| 1  | 452.990176600734 | 452.990176600734 | 1 + 499·u₁ |
| 23 | 52.8091880203512 | 52.80918802035124 | 1 + 149·u₅₄₀ |
| 67 | 30.7795606057604 | 30.779560605760356 | 1 + 149·u₅₈₄ |
| 99 | 9.87043301032611 | 9.870433010326105 | 1 + 79·u₈₄₀ |

`compare.csv` has all 183 rows.

## Supporting observations (`python checks.py`, needs scipy)

1. **The published panel was plotted from these values.** The SNc outliers at ~450, ~370 and
   ~150 ms are 450.45, 370.71 and 150.28 in the source. The bars (~65, ~50 and ~96 ms) match the
   source means of 66.4, 51.0 and 98.3, and the MSN dot cloud reaches 485 ms, the source maximum.
   `published_suppl_fig5g.png` is the panel, rendered from the Supplementary Information PDF.
2. **The significance star rests on the generated values.** A Mann-Whitney test of SNc vs MSN on
   the source gives p = 0.0025, which fits "**p < 0.0073".
3. **The legend's n does not match the data.** It gives 58 SNc ROIs, 6 DA mice and 188 MSN ROIs.
   The panel and the source have 23, 7 and 183.
4. **The "ns, p = 0.18" does not reproduce.** SNc vs DA sensor on the source gives p = 0.39.
5. **Without the generated rows the comparison still holds.** The 20 unexplained MSN rows have a
   median of 167 ms, and SNc vs those rows gives p = 2.7 × 10⁻⁵. So the paper's qualitative
   statement does not depend on the generated values, but the published panel and test do.

## Not explained

- **What the 20 unexplained rows are.** They may be the real measurements, or values generated
  some other way.
- **The 517 and 224 draws between blocks.** They were not found in this sheet.
- **Why the values were generated.** A placeholder column that was never replaced would fit; so
  would padding a small set of real measurements up to the stated n.

## How it was found

The `rngdetect` screen of supplementary spreadsheets in the PMC Open Access corpus flagged it
(phase 2, batch 1 part 2, run `runs/pmc_sheets_batch1/part02`, 2026-11-10). It reported 4 tier-1
hits on the MSN column, all MATLAB default stream (`numpy_legacy` seed 5489 uniform), with 180-711
bits of excess evidence. The block structure, the plotted panel and the tests were then checked by
hand (2026-11-11).

A second paper from the same group (PMC12002635, *PLOS Biology* 2025) has the same pattern in its
S1 Data; see that folder.

## Status

- The authors and the journal have not been contacted.
- This folder documents a reproducible numerical match. It does not establish how or why the
  values entered the source data and the figure.

`sources/` (not committed) holds the Source Data workbook, the Supplementary Information PDF and
the article's Europe PMC XML for local reference, all from the PMC Open Access bucket
(`pmc-oa-opendata`, MD5-checked).
