"""Internal-consistency checks on Table 2 of PMC4106113 that need no random-number generator.

1. Which rows the summary statistics quoted in the text were computed from.
2. Whether each "Average calculated volume" can be a mean of three whole-mL volumes, as the
   design implies: 3 users initialise the algorithm on each scan and the volumes are averaged.
3. The sign pattern of "% Error" in the two row blocks.

Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np

rows = list(csv.DictReader(open(Path(__file__).resolve().parent / "table2.csv")))
col = lambda k: np.array([float(r[k]) for r in rows])
man, calc, ab, pe, dice = (col(k) for k in ("manual_ml", "calc_ml", "abs_err_ml", "pct_err", "dice"))
blocks = {"rows 1-34": slice(0, 34), "rows 1-20": slice(0, 20), "rows 21-34": slice(20, 34)}

print("1. Summary statistics (mean ± SD, sample SD)")
print("   text: 'average volumetric error of 72.38 ± 61.46 mL' and "
      "'average absolute percentage error of 2.78 ± 4.39%'; abstract: 'accuracy of 97.22%'")
for name, s in blocks.items():
    print(f"   {name:10s}  abs error {ab[s].mean():8.4f} ± {ab[s].std(ddof=1):7.4f} mL | "
          f"% error (signed) {pe[s].mean():6.2f} ± {pe[s].std(ddof=1):4.2f} | "
          f"|% error| {np.abs(pe[s]).mean():5.2f} ± {np.abs(pe[s]).std(ddof=1):4.2f} | "
          f"Dice {dice[s].mean():.3f} ± {dice[s].std(ddof=1):.3f}")

print("\n2. Is 3 x 'Average calculated volume' a whole number of mL (mean of three integer volumes)?")
for name, s in list(blocks.items())[1:]:
    frac = np.abs(np.round(3 * calc[s]) - 3 * calc[s])
    print(f"   {name:10s}  {int((frac < 0.015).sum())} of {len(frac)} rows")

print("\n3. Sign of '% Error'")
for name, s in list(blocks.items())[1:]:
    print(f"   {name:10s}  {int((pe[s] < 0).sum())} negative, {int((pe[s] > 0).sum())} positive; "
          f"range {pe[s].min():.2f} to {pe[s].max():.2f}")

print("\n4. The 2012 dissertation (Goryawala, FIU, defended 23 March 2012), Table 6.3")
d = list(csv.DictReader(open(Path(__file__).resolve().parent / "dissertation_2012_table6_3.csv")))
cols = ("manual_ml", "calc_ml", "abs_err_ml", "pct_err")
same = sum(all(float(a[c]) == float(b[c]) for c in cols) for a, b in zip(d, rows[:20]))
print(f"   {len(d)} datasets; {same} of {len(d)} rows identical to rows 1-{len(d)} of the 2014 Table 2 "
      f"(4 columns). The dissertation has no Dice column and no rows 21-34.")
