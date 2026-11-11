"""Regenerate the "MSN Invididual Neuron" latencies of Supplementary Fig. 5g in PMC10636191 from
MATLAB's default random stream.

Paper: Chen A. P. F., Chen L., Shi K. W., Cheng E., Ge S., Xiong Q. "Nigrostriatal dopamine
modulates the striatal-amygdala pathway in auditory fear conditioning." Nature Communications
2023; 14: 7231. https://doi.org/10.1038/s41467-023-43066-9

Source data: 41467_2023_43066_MOESM4_ESM.xlsx, sheet "Suppl Fig 5G", column F
("MSN Invididual Neuron", row label "Mean latency (ms)"), transcribed to suppl_fig5g.csv.

MATLAB's `rand` at startup (equivalently `rng('default')`) is the Mersenne Twister seeded with
5489, and each double is built from two 32-bit outputs exactly as NumPy's legacy
`RandomState.random_sample` builds it. So `np.random.RandomState(5489).random_sample()` gives the
same doubles as MATLAB's `rand` in a fresh session. `replay.m` is the MATLAB/Octave version.

Run:  python replay.py      (needs only numpy; exits non-zero if any claimed cell fails)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the generating recipe ---------------------------------------------------------------
u = np.random.RandomState(5489).random_sample(924)   # MATLAB: rng('default'); u = rand(924,1)
# (data rows, stream positions, a, b): column values = a + b*u[positions]
SEGMENTS = [
    ((0, 23), (0, 23), 1, 499),        # MATLAB: 1 + 499*rand(23,1)
    ((23, 47), (540, 564), 1, 149),    # after 517 other draws: 1 + 149*rand(24,1)
    ((67, 99), (584, 616), 1, 149),    # 1 + 149*rand(32,1); draws 564-583 not identified
    ((99, 183), (840, 924), 1, 79),    # after 224 other draws: 1 + 79*rand(84,1)
]

# --- compare with the published source data ----------------------------------------------
rows = list(csv.DictReader(open(HERE / "suppl_fig5g.csv")))
msn = np.array([float(r["msn_latency_ms"]) for r in rows if r["msn_latency_ms"]])
assert len(msn) == 183, len(msn)

out, n_ok, n_claimed = [], 0, 0
gen = np.full(len(msn), np.nan)
for (r0, r1), (s0, s1), a, b in SEGMENTS:
    gen[r0:r1] = a + b * u[s0:s1]
for i, p in enumerate(msn):
    claimed = not np.isnan(gen[i])
    ok = claimed and abs(p - gen[i]) <= 1e-9 * max(1.0, abs(p))
    n_claimed += claimed
    n_ok += ok
    out.append({"data_index": i, "sheet_row": rows[i]["row"], "published": repr(float(p)),
                "generated": "" if not claimed else repr(float(gen[i])),
                "abs_diff": "" if not claimed else f"{abs(p - gen[i]):.3g}",
                "match": "yes" if ok else ("NO" if claimed else "not claimed")})

with open(HERE / "compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"{'rows':>9} | {'recipe':>16} | {'stream draws':>12} | matched | max |diff|")
for (r0, r1), (s0, s1), a, b in SEGMENTS:
    d = np.abs(msn[r0:r1] - gen[r0:r1])
    k = int((d <= 1e-9 * np.maximum(1.0, np.abs(msn[r0:r1]))).sum())
    print(f"{r0:>4}-{r1 - 1:<4} | {f'{a} + {b}*rand':>16} | {f'{s0}-{s1 - 1}':>12} | {k:>3}/{r1 - r0:<3} | {d.max():.1e}")
print(f"{'47-66':>9} | {'(not identified)':>16} | {'564-583?':>12} |   -     |")
print("\nfirst rows, published vs generated:")
for r in out[:5]:
    print(f"  row {r['data_index']:>3}: {float(r['published']):.10f}  {float(r['generated']):.10f}")
print(f"\n{n_ok} of {n_claimed} claimed cells reproduced (183 values in the column; "
      f"{n_claimed / len(msn):.0%} claimed).")
sys.exit(0 if n_ok == n_claimed else 1)
