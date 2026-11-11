"""Checks on Supplementary Fig. 5g of PMC10636191 that need no random-number generator.

1. The plotted panel against the source data: group sizes, means, SEM, extreme points.
2. The published test: Mann-Whitney SNc vs MSN ("**p < 0.0073") and SNc vs DA sensor ("ns, p = 0.18").
3. The same tests with the generated MSN rows removed.
4. The distribution of the MSN column: flat blocks with hard upper edges at 500, 150 and 80 ms.

Run:  python checks.py      (numpy and scipy)
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

rows = list(csv.DictReader(open(Path(__file__).resolve().parent / "suppl_fig5g.csv")))
col = lambda k: np.array([float(r[k]) for r in rows if r[k]])
snc, da, msn = col("snc_latency_ms"), col("da_sensor_latency_ms"), col("msn_latency_ms")
GENERATED = np.r_[0:47, 67:183]                       # data rows reproduced by replay.py
real_like = np.setdiff1d(np.arange(len(msn)), GENERATED)

print("1. Source data vs the published panel (Supplementary Information p. 10, panel g)")
print("   legend: 'SNc neuronal ROI (n = 58 from 6 mice), DA sensor FOV (n = 6 mice), and auditory")
print("   striatal neuronal ROI (n = 188 from 6 mice). Error bars are SEM (Mann-Whitney test; ns,")
print("   p = 0.18; **p < 0.0073)'")
for name, x in (("SNc neuron", snc), ("DA sensor", da), ("MSN", msn)):
    print(f"   {name:10s} n = {len(x):3d}  mean {x.mean():6.1f}  SEM {x.std(ddof=1) / np.sqrt(len(x)):5.1f}  "
          f"median {np.median(x):6.1f}  max {x.max():6.1f}")
print("   The panel shows SNc points at ~450, ~370 and ~150 ms (source: "
      f"{', '.join(f'{v:.2f}' for v in sorted(snc)[-3:][::-1])}), bars at ~65 / ~50 / ~96 ms,")
print("   and MSN points up to ~485 ms: the panel was plotted from these values. Its n (23, 7, 183)")
print("   differs from the legend's n (58, 6, 188).")

print("\n2. The published tests, recomputed from the source data (two-sided Mann-Whitney U)")
print(f"   SNc vs MSN:       p = {mannwhitneyu(snc, msn).pvalue:.4f}   (published: **, p < 0.0073)")
print(f"   SNc vs DA sensor: p = {mannwhitneyu(snc, da).pvalue:.4f}   (published: ns, p = 0.18)")

print("\n3. Without the 163 generated MSN rows (20 rows left, data rows 47-66)")
print(f"   remaining MSN: n = {len(real_like)}, mean {msn[real_like].mean():.1f}, median {np.median(msn[real_like]):.1f}")
print(f"   SNc vs remaining MSN: p = {mannwhitneyu(snc, msn[real_like]).pvalue:.2g}")

print("\n4. MSN column by block (the generated blocks are uniform with hard edges)")
for (a, b), hi in (((0, 23), 500), ((23, 47), 150), ((47, 67), None), ((67, 99), 150), ((99, 183), 80)):
    x = msn[a:b]
    edge = f"all in [1, {hi}]: {bool(((x >= 1) & (x <= hi)).all())}" if hi else "not generated"
    print(f"   rows {a:3d}-{b - 1:<3d} n = {b - a:3d}  min {x.min():6.1f}  max {x.max():6.1f}  "
          f"mean {x.mean():6.1f}  ({edge})")
