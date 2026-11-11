"""Regenerate the S1 File dataset of PMC13274890 from np.random.seed(42).

Paper: "Phenotypic characterization of Landim and Pafúri goat populations in Southern Mozambique
based on morpho-structural traits and zoometric indices", PLOS One 2026, e0331271.
https://doi.org/10.1371/journal.pone.0331271

The supplementary dataset (S1 File, pone.0331271.s001.xlsx, transcribed in s1_file.csv) has 137
goats: 77 Landim (L001-L077) and 60 Pafúri (P001-P060). This script regenerates:
  - all 7 morphometric columns, 137 x 7 = 959 cells, as np.random.normal(mean, sd, n) rounded to
    2 decimals, where (mean, sd) are exactly the "mean ± SD" values printed in the paper's Table 4;
  - 13 categorical columns-by-breed (coat colour, facial profile, beard, horn shape and orientation,
    hair type, apparent weight) as np.random.choice(options, n, p=...), continuing the same stream,
    with p equal to the percentages printed in the paper's Table 3 wherever the data allow it.
Columns that are constant within a breed (ear type, Pafúri facial profile) and Sex (the last
three animals of each breed are male) take no draws.

Run:  python replay.py      (needs only numpy; exits non-zero if any cell fails to reproduce)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the generating recipe ---------------------------------------------------------------
N = {"Landim": 77, "Pafúri": 60}
TRAITS = ["Head_Length_cm", "Head_Width_cm", "Ear_Length_cm", "Horn_Length_cm",
          "Withers_Height_cm", "Thoracic_Perimeter_cm", "Body_Length_cm"]
# (mean, sd) per trait, exactly as printed in Table 4 ("Morphometric characteristics", female)
TABLE4 = {
    "Landim": [(17.3, 0.65), (11.1, 0.57), (13.1, 0.52), (19.2, 0.83), (58.7, 1.20), (66.9, 1.25), (67.3, 1.73)],
    "Pafúri": [(17.4, 0.75), (11.2, 0.59), (13.2, 0.49), (19.0, 0.80), (58.5, 1.66), (67.2, 2.27), (67.1, 6.11)],
}

np.random.seed(42)
gen = {b: {} for b in N}
for breed in ("Landim", "Pafúri"):
    for trait, (mean, sd) in zip(TRAITS, TABLE4[breed]):
        gen[breed][trait] = [f"{v:.2f}" for v in np.random.normal(mean, sd, N[breed])]   # draws 0-958

# categorical columns, in the order they take draws from the stream (draws 0-898 of the
# uniform stream that follows the normals). p: Table 3 percentages, except coat colour (see README).
CATEGORICAL = [
    ("Landim", "Coat_Colour", ["Spotted/Mixed", "Brown", "Black", "White"], [0.32, 0.29, 0.24, 0.15]),
    ("Pafúri", "Coat_Colour", ["Spotted/Mixed", "Brown", "Black", "White"], [0.30, 0.30, 0.20, 0.20]),
    ("Landim", "Facial_Profile", ["Convex", "Concave"], [0.579, 0.421]),
    ("Pafúri", "Beard_Presence", ["Yes", "No"], [0.367, 0.633]),
    ("Landim", "Beard_Presence", ["Yes", "No"], [0.24, 0.76]),
    ("Landim", "Horn_Shape", ["Straight", "Spiral", "Curved"], [0.368, 0.316, 0.316]),
    ("Landim", "Horn_Orientation", ["Curved backward", "Curved upward", "Lateral"], [0.368, 0.368, 0.263]),
    ("Pafúri", "Horn_Shape", ["Spiral", "Curved"], [0.824, 0.176]),
    ("Pafúri", "Horn_Orientation", ["Lateral", "Curved backward"], [0.824, 0.176]),
    ("Landim", "Hair_Type", ["Short", "Medium", "Long"], [0.70, 0.25, 0.05]),
    ("Pafúri", "Hair_Type", ["Short", "Medium", "Long"], [0.60, 0.30, 0.10]),
    ("Landim", "Apparent_Weight", ["Heavy", "Intermediate", "Light"], [0.22, 0.50, 0.28]),
    ("Pafúri", "Apparent_Weight", ["Heavy", "Intermediate", "Light"], [0.38, 0.47, 0.15]),
]
for breed, col, options, p in CATEGORICAL:
    p = np.array(p) / np.sum(p)          # Table 3 rows can sum to 99.9 or 100.1
    gen[breed][col] = list(np.random.choice(options, N[breed], p=p))

# --- compare with the published dataset ----------------------------------------------------
rows = list(csv.DictReader(open(HERE / "s1_file.csv", encoding="utf-8")))
by_breed = {b: [r for r in rows if r["Breed"] == b] for b in N}

out, tally = [], {}
for breed in N:
    for i, r in enumerate(by_breed[breed]):
        for col, vals in gen[breed].items():
            ok = r[col] == vals[i]
            kind = "numeric" if col in TRAITS else "categorical"
            k = tally.setdefault(kind, [0, 0])
            k[0] += ok
            k[1] += 1
            out.append({"animal": r["Animal_ID"], "column": col, "published": r[col], "generated": vals[i],
                        "match": "yes" if ok else "NO"})

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for breed in N:
    print(f"{breed}: " + ", ".join(f"{c} {sum(o['match'] == 'yes' for o in out if o['column'] == c and o['animal'][0] == breed[0])}/{N[breed]}"
                                   for c in gen[breed]))
for kind, (ok, n) in tally.items():
    print(f"{kind}: {ok} of {n} cells reproduced")
ok = sum(v[0] for v in tally.values())
n = sum(v[1] for v in tally.values())
print(f"\n{ok} of {n} published cells reproduced exactly ({tally['numeric'][0]} measurements at 2 decimals, "
      f"{tally['categorical'][0]} categorical traits).")
sys.exit(0 if ok == n else 1)
