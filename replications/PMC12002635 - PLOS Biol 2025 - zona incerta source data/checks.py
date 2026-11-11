"""Does the S1 Data reproduce the published panels of PMC12002635? (needs no random-number generator)

1. S8 Fig B: box plots of the contralateral preference index for n = 61 neurons at evidence
   strength 1 and 0, "paired t-test; p = 0.883". The source rows have 61 values each.
2. S5 Fig C: opto-tagging latencies of 30 PV neurons, "laser evoked spiking at short latencies
   (< 10 ms)".
3. Fig 1C: the 61-value row under "Mean" is the S8B row, not a firing-rate trace.

The published values were read off the figures (published_S8B.png, published_S5C.png, cropped from
the PLOS TIFFs in sources/); the box-plot quantities are accurate to about ±0.01.

Run:  python checks.py      (numpy and scipy)
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "sfig8_evidence_strength.csv")))
es1 = np.array([float(r["es1_row23"]) for r in rows])
es0 = np.array([float(r["es0_row26"]) for r in rows])
f1c = np.array([float(r["fig1c_row5"]) for r in rows])
lat = np.array([float(r["latency_ms"]) for r in csv.DictReader(open(HERE / "sfig5c_latency.csv"))])

# read from the published S8B box plots (pixel scale on the y axis: 1 -> 230 px, 0 -> 597 px)
PUBLISHED_S8B = {"ES = 1": dict(low=-0.19, q1=0.06, median=0.16, q3=0.26, high=0.50),
                 "ES = 0": dict(low=-0.35, q1=0.03, median=0.12, q3=0.36, high=0.71)}

print("1. S8 Fig B: source rows vs the published box plots")
print(f"   {'':8s} {'':10s} {'low':>6} {'Q1':>6} {'median':>7} {'Q3':>6} {'high':>6}")
for name, x in (("ES = 1", es1), ("ES = 0", es0)):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    low, high = x[x >= q1 - 1.5 * iqr].min(), x[x <= q3 + 1.5 * iqr].max()   # MATLAB boxplot whiskers
    p = PUBLISHED_S8B[name]
    print(f"   {name:8s} {'published':10s} {p['low']:6.2f} {p['q1']:6.2f} {p['median']:7.2f} {p['q3']:6.2f} {p['high']:6.2f}")
    print(f"   {'':8s} {'S1 Data':10s} {low:6.2f} {q1:6.2f} {med:7.2f} {q3:6.2f} {high:6.2f}"
          f"   (negatives: {int((x < 0).sum())})")
print(f"   paired t-test on the S1 Data rows: p = {ttest_rel(es1, es0).pvalue:.4f}   (published: p = 0.883)")
print("   => the S1 Data rows cannot be what S8B plots: the panel has negative indices and a")
print("      non-significant difference; the rows are all in 0-0.25 and differ at p < 0.005.")

print("\n2. S5 Fig C: source latencies vs the published scatter")
print(f"   S1 Data: n = {len(lat)}, min {lat.min():.2f}, max {lat.max():.2f} ms; "
      f"{len(np.unique(np.round(lat, 1)))} distinct values at 0.1 ms; "
      f"> 10 ms: neuron(s) {', '.join(str(i + 1) for i in np.nonzero(lat > 10)[0])} ({lat[lat > 10].round(2).tolist()})")
print("   published panel: latencies on a ~1 ms grid (about 1.5, 2.5, ... 8.5 ms), about 12 neurons")
print("   at ~1.5 ms, and one neuron past the 10 ms line (~12.5 ms) at neuron ~21.")
print(f"   S1 Data values within 0.05 ms of 1.5: {int((np.abs(lat - 1.5) < 0.05).sum())}")
print("   => the S1 Data does not reproduce the panel; its one value past 10 ms is the +3 shifted draw.")

print("\n3. Fig 1C row 5 (under 'Mean' of 'Example Neuronal Traces')")
print(f"   identical to S8 row 26 (ES = 0): {bool(np.array_equal(f1c, es0))}; 61 values in 0-{f1c.max():.3f}")
print("   The published Fig 1C shows ~25-bin PSTH traces on a 0-30 spikes/s scale with a clear")
print("   contralateral rise; a flat 0-0.19 row of 61 values cannot be that trace.")
