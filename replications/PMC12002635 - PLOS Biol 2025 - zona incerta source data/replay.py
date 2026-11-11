"""Regenerate S1 Data cells of PMC12002635 (S5C latencies, S8 evidence-strength rows, Fig 1C row)
from MATLAB's default random stream.

Paper: Chen L., Wang X., Liu H., He C., Chen A. P. F., Chen L., Kim T. A., Xiong Q. "The zona
incerta negatively regulates the red nucleus during movement cued by sound signals." PLOS Biology
2025; 23(4): e3003092. https://doi.org/10.1371/journal.pbio.3003092

Source data: S1 Data, pbio.3003092.s009.xlsx, transcribed to sfig5c_latency.csv (sheet SFig5C) and
sfig8_evidence_strength.csv (sheet SFig8A rows 23 and 26, sheet Fig1C row 5).

MATLAB's `rand` at startup (equivalently `rng('default')`) is the Mersenne Twister seeded with
5489, and each double is built from two 32-bit outputs exactly as NumPy's legacy
`RandomState.random_sample` builds it. `replay.m` is the MATLAB/Octave version.

Run:  python replay.py      (needs only numpy; exits non-zero if any claimed cell fails)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
close = lambda a, b: np.abs(a - b) <= 1e-12 * np.maximum(1.0, np.abs(a))

# --- the generating recipe ---------------------------------------------------------------
u = np.random.RandomState(5489).random_sample(182)   # MATLAB: rng('default'); u = rand(182,1)
s5c = 10 * u[0:30]                                   # SFig5C "latency(n = 30)"
s5c[1] += 3                                          # one value shifted by exactly +3 ms
es1 = 0.25 * u[60:121]                               # SFig8A row 23, "evidencestrenght =1" (61)
es0_tail = 0.195 * u[122:182]                        # SFig8A row 26, "evidencestrenght =0", values 2-61
# draws 30-59 and 121 were not found in the workbook

# --- compare with the published S1 Data ----------------------------------------------------
lat = np.array([float(r["latency_ms"]) for r in csv.DictReader(open(HERE / "sfig5c_latency.csv"))])
rows = list(csv.DictReader(open(HERE / "sfig8_evidence_strength.csv")))
r23 = np.array([float(r["es1_row23"]) for r in rows])
r26 = np.array([float(r["es0_row26"]) for r in rows])
f1c = np.array([float(r["fig1c_row5"]) for r in rows])

checks = [
    ("SFig5C latency, 30 neurons", lat, s5c, slice(0, 30)),
    ("SFig8A row 23 (ES = 1), 61 values", r23, es1, slice(0, 61)),
    ("SFig8A row 26 (ES = 0), values 2-61", r26[1:], es0_tail, slice(0, 60)),
    ("Fig1C row 5 = SFig8A row 26, 61 values", f1c, r26, slice(0, 61)),
]
out, total_ok, total = [], 0, 0
for name, pub, gen, s in checks:
    ok = close(pub[s], gen[s])
    total_ok += int(ok.sum())
    total += ok.size
    print(f"{name:42s} {int(ok.sum()):3d} of {ok.size:3d} reproduced   max |diff| {np.abs(pub[s] - gen[s]).max():.1e}")
    for i, (p, g, k) in enumerate(zip(pub[s], gen[s], ok)):
        out.append({"cells": name, "index": i, "published": repr(float(p)), "generated": repr(float(g)),
                    "match": "yes" if k else "NO"})

with open(HERE / "compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"\nSFig5C neuron 2: published {lat[1]:.10f} = 10*u[1] + 3 = {10 * u[1]:.10f} + 3")
print(f"SFig8A row 26, value 1 (not reproduced): {float(r26[0])!r}")
print(f"\n{total_ok} of {total} claimed cells reproduced.")
sys.exit(0 if total_ok == total else 1)
