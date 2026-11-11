# PMC12002635: S1 Data cells that are generated and do not match the figures

**Paper.** Chen L., Wang X., Liu H., He C., Chen A. P. F., Chen L., Kim T. A., Xiong Q. "The zona
incerta negatively regulates the red nucleus during movement cued by sound signals." *PLOS
Biology* 2025; 23(4): e3003092.
[doi:10.1371/journal.pbio.3003092](https://doi.org/10.1371/journal.pbio.3003092) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12002635). SUNY Stony Brook.

**Funding stated.** "SUNY Stony Brook internal fund to Q.X., and the Thomas Hartman Center for
Parkinson's Research to Q.X." No federal funder is named.

**Dataset.** The S1 Data workbook (`pbio.3003092.s009.xlsx`) has one sheet per figure panel; each
figure legend ends "Underlying data can be found in the S1 Data". The Data Availability statement
says "All relevant data are within the paper and its Supporting Information files". Three places in
it are transcribed here:

| file | sheet / rows | published as |
|---|---|---|
| `sfig5c_latency.csv` | `SFig5C`, 30 values | "latency(n = 30)": opto-tagging latencies of 30 PV neurons (S5 Fig C) |
| `sfig8_evidence_strength.csv`, `es1_row23` | `SFig8A` row 23, 61 values | "evidencestrenght =1": preference index of the n = 61 neurons (S8 Fig B) |
| `sfig8_evidence_strength.csv`, `es0_row26` | `SFig8A` row 26, 61 values | "evidencestrenght =0", same neurons |
| `sfig8_evidence_strength.csv`, `fig1c_row5` | `Fig1C` row 5, 61 values | under "Mean" of "Example Neuronal Traces" (Fig 1C) |

## Finding

**212 cells** are MATLAB's default random stream, scaled, with one value shifted by exactly 3:

```matlab
rng('default')                     % or a fresh MATLAB session (Mersenne Twister, seed 5489)
u = rand(182, 1);
s5c = 10*u(1:30);  s5c(2) = s5c(2) + 3;   % SFig5C latencies: uniform 0-10 ms, neuron 2 + 3 ms
es1 = 0.25*u(61:121);                     % SFig8A row 23 (61 values)
es0 = [0.18757...; 0.195*u(123:182)];     % SFig8A row 26 (first value not reproduced)
fig1c_row5 = es0;                         % Fig1C row 5 is an exact copy of SFig8A row 26
```

- **SFig5C, 30 of 30.** 29 values are `10*rand` exactly. Neuron 2 is 12.0579…, which is
  `10*rand` (9.0579…) plus exactly 3.000000000. It is the only value above 10 ms.
- **SFig8A row 23, 61 of 61:** `0.25*rand`, draws 60-120.
- **SFig8A row 26, 60 of 61:** `0.195*rand`, draws 122-181. The first value (0.187570…) is not
  reproduced.
- **Fig1C row 5, 61 of 61:** byte-identical to SFig8A row 26.
- The blocks come from one stream in order. Draws 30-59 and 121 were not found in the workbook.

Run `python replay.py` (NumPy only), or `octave replay.m` / MATLAB. `replay.py` writes `compare.csv`
and exits non-zero on any mismatch:

    SFig5C latency, 30 neurons                  30 of  30 reproduced
    SFig8A row 23 (ES = 1), 61 values           61 of  61 reproduced
    SFig8A row 26 (ES = 0), values 2-61         60 of  60 reproduced
    Fig1C row 5 = SFig8A row 26, 61 values      61 of  61 reproduced

## The published figures are not plotted from these cells (`python checks.py`, needs scipy)

Unlike PMC10636191, these generated cells do **not** reproduce the published panels. The figures
look like real data; the S1 Data cells for them do not.

1. **S8 Fig B** (`published_S8B.png`) shows the preference index at evidence strength 1 and 0,
   "n = 61 neurons … paired t-test; p = 0.883".

   | | low | Q1 | median | Q3 | high |
   |---|---|---|---|---|---|
   | ES = 1, published | −0.19 | 0.06 | 0.16 | 0.26 | 0.50 |
   | ES = 1, S1 Data   |  0.00 | 0.06 | 0.13 | 0.19 | 0.25 |
   | ES = 0, published | −0.35 | 0.03 | 0.12 | 0.36 | 0.71 |
   | ES = 0, S1 Data   |  0.00 | 0.04 | 0.08 | 0.14 | 0.19 |

   The S1 Data rows have no negative values, and a paired t-test on them gives p = 0.0046, not
   0.883. (Published values read off the figure, ±0.01.)
2. **S5 Fig C** (`published_S5C.png`) shows latencies on a ~1 ms grid (about 1.5, 2.5 … 8.5 ms),
   about 12 neurons near 1.5 ms, and one neuron at ~12.5 ms (neuron ~21). The S1 Data values are
   continuous on 0-10 ms, none within 0.05 ms of 1.5, and the one above 10 ms is neuron 2. The
   legend states latencies "< 10 ms"; the +3 shift gives the S1 Data a single value past 10 ms,
   as in the panel.
3. **Fig 1C** shows PSTH traces of ~25 time bins on a 0-30 spikes/s scale, with a clear
   contralateral rise. The 61-value row under "Mean" is the S8B evidence-strength-0 row, with
   values between 0 and 0.19.

## Not explained

- **Where the plotted data are.** The panels look like real recordings; their data are not in the
  S1 Data.
- **The first value of SFig8A row 26** (0.187570…), and draws 30-59 and 121.
- **Why the cells were generated.** Placeholders for panels whose data were not exported would fit
  most of it. The +3 shift, which matches the source to the panel's single >10 ms outlier, and the
  copy of an S8 row into Fig 1C need an explanation.

## How it was found

The `rngdetect` screen of supplementary spreadsheets in the PMC Open Access corpus flagged it
(phase 2, batch 1 part 2, run `runs/pmc_sheets_batch1/part02`, 2026-11-10). It reported 4 tier-1
hits (SFig5C, SFig8A rows 23 and 26, Fig1C row 5), all MATLAB default stream, with 282-662 bits of
excess evidence. The +3 value, the copy and the comparison with the published panels were worked
out by hand (2026-11-11).

The same group's 2023 *Nature Communications* paper (PMC10636191) has generated values in its
Source Data that *were* plotted; see that folder.

## Status

- The authors and the journal have not been contacted.
- This folder documents a reproducible numerical match and a mismatch between the S1 Data and the
  published panels. It does not establish how or why the values entered the S1 Data.

`sources/` (not committed) holds the S1 Data workbook, the S5 and S8 TIFFs, the Fig 1 JPEG and the
article's Europe PMC XML for local reference, all from the PMC Open Access bucket
(`pmc-oa-opendata`, MD5-checked).
