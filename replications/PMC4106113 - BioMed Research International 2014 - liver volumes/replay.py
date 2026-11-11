"""Regenerate rows 21-34 of Table 2 in PMC4106113 from MATLAB's default random stream.

Paper: Goryawala et al., "A Low-Interaction Automatic 3D Liver Segmentation Method Using
Computed Tomography for Selective Internal Radiation Therapy", BioMed Research International
2014, Article ID 198015. https://doi.org/10.1155/2014/198015

MATLAB's `rand` at startup (equivalently `rng('default')`) is the Mersenne Twister seeded with
5489, and each double is built from two 32-bit outputs exactly as NumPy's legacy
`RandomState.random_sample` builds it. So `np.random.RandomState(5489).random_sample()` gives the
same doubles as MATLAB's `rand` in a fresh session. `replay.m` is the MATLAB version.

Run:  python replay.py      (needs only numpy; exits non-zero if any cell fails to reproduce)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the generating recipe ---------------------------------------------------------------
rs = np.random.RandomState(5489)          # MATLAB: rng('default')  (or a fresh session)
rs.random_sample(350)                     # MATLAB: rand(350,1)  -- 350 earlier draws, discarded
manual = 750 + 1500 * rs.random_sample(14)    # MATLAB: manual = 750 + 1500*rand(14,1)
err = -10 + 9 * rs.random_sample(14)          # MATLAB: err    = -10 + 9*rand(14,1)
calc = manual * (1 + err / 100)                # MATLAB: calc   = manual .* (1 + err/100)
abs_err = np.abs(manual - calc)                # MATLAB: abserr = abs(manual - calc)
# every column is then printed with 2 decimals

# --- compare with the published table ----------------------------------------------------
rows = list(csv.DictReader(open(HERE / "table2.csv")))
pub = rows[20:34]                                        # patients 21-34
gen = {"manual_ml": manual, "calc_ml": calc, "abs_err_ml": abs_err, "pct_err": err}

out, n_ok, n = [], 0, 0
for i, r in enumerate(pub):
    row = {"number": r["number"]}
    for col, g in gen.items():
        p = float(r[col])
        s = f"{g[i]:.2f}"
        ok = abs(float(s) - p) < 1e-9
        n_ok += ok
        n += 1
        row[f"{col}_published"] = r[col]
        row[f"{col}_generated"] = s
        row[f"{col}_match"] = "yes" if ok else "NO"
    out.append(row)

with open(HERE / "compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

hdr = f"{'#':>3} | {'manual (pub / gen)':>21} | {'calc (pub / gen)':>21} | {'abs err (pub / gen)':>17} | {'% err (pub / gen)':>15}"
print(hdr)
print("-" * len(hdr))
for r in out:
    print(f"{r['number']:>3} | {r['manual_ml_published']:>10} {r['manual_ml_generated']:>10} | "
          f"{r['calc_ml_published']:>10} {r['calc_ml_generated']:>10} | "
          f"{r['abs_err_ml_published']:>8} {r['abs_err_ml_generated']:>8} | "
          f"{r['pct_err_published']:>7} {r['pct_err_generated']:>7}")
print(f"\n{n_ok} of {n} published cells (rows 21-34, four columns) reproduced exactly at 2 decimals.")
sys.exit(0 if n_ok == n else 1)
