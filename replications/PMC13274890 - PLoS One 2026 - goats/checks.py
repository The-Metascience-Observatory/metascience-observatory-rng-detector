"""Consistency checks between the S1 File dataset and the paper's own tables (no generator needed).

1. Table 4 means ± SDs vs the dataset's female means ± SDs.
2. Table 4 p-values vs a one-way ANOVA on the dataset's females.
3. Table 2 coat-colour counts vs the dataset.
4. The zoometric "pelvic" and "dactyl" indices use head measurements; Pelvic Index = Cephalic Index.
5. Where the males are.

Run:  python checks.py      (numpy only; scipy is used for the ANOVA if installed)
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "s1_file.csv", encoding="utf-8")))
TRAITS = ["Head_Length_cm", "Head_Width_cm", "Ear_Length_cm", "Horn_Length_cm",
          "Withers_Height_cm", "Thoracic_Perimeter_cm", "Body_Length_cm"]
TABLE4 = {  # Landim female, Pafúri female, p-value -- as printed
    "Head_Length_cm": ((17.3, 0.65), (17.4, 0.75), 0.856),
    "Head_Width_cm": ((11.1, 0.57), (11.2, 0.59), 0.894),
    "Ear_Length_cm": ((13.1, 0.52), (13.2, 0.49), 0.900),
    "Horn_Length_cm": ((19.2, 0.83), (19.0, 0.80), 0.856),
    "Withers_Height_cm": ((58.7, 1.20), (58.5, 1.66), 0.946),
    "Thoracic_Perimeter_cm": ((66.9, 1.25), (67.2, 2.27), 0.924),
    "Body_Length_cm": ((67.3, 1.73), (67.1, 6.11), 0.972),
}


def col(breed, name, sex=None):
    return np.array([float(r[name]) for r in rows if r["Breed"] == breed and (sex is None or r["Sex"] == sex)])


def anova_p(a, b):
    try:
        from scipy.stats import f_oneway
        return f_oneway(a, b).pvalue
    except ImportError:          # two groups: F = t^2; p from the F distribution needs scipy
        return float("nan")


print("1-2. Table 4 (female) vs the dataset's females")
print(f"{'trait':<22} {'Landim: paper':>14} {'data':>14} | {'Pafúri: paper':>14} {'data':>14} | {'p paper':>7} {'p data':>7}")
for t, ((lm, ls), (pm, ps), p) in TABLE4.items():
    a, b = col("Landim", t, "F"), col("Pafúri", t, "F")
    print(f"{t:<22} {lm:>7.1f} ± {ls:<4.2f} {a.mean():>7.2f} ± {a.std(ddof=1):<4.2f} | "
          f"{pm:>7.1f} ± {ps:<4.2f} {b.mean():>7.2f} ± {b.std(ddof=1):<4.2f} | {p:>7.3f} {anova_p(a, b):>7.3f}")

print("\n3. Coat colour, Landim / Pafúri counts")
table2 = {"Black": (18, 12), "Brown": (21, 18), "White": (12, 10), "Spotted/Mixed (pattern)": (19, 15)}
for c, (lp, pp) in table2.items():
    key = c.split(" ")[0]
    ld = sum(r["Breed"] == "Landim" and r["Coat_Colour"] == key for r in rows)
    pd_ = sum(r["Breed"] == "Pafúri" and r["Coat_Colour"] == key for r in rows)
    print(f"  {c:<24} Table 2: {lp:>2} / {pp:>2}    dataset: {ld:>2} / {pd_:>2}")

print("\n4. Zoometric indices (Table 1 formulas)")
HL, HW, WH, TP, BL = (np.array([float(r[c]) for r in rows]) for c in
                      ("Head_Length_cm", "Head_Width_cm", "Withers_Height_cm", "Thoracic_Perimeter_cm", "Body_Length_cm"))
print("  Pelvic Index         = (HW / HL) x 100  -- the same formula as the Cephalic Index")
print("  Dactyl-thoracic      = (HW / TP) x 100  -- normally cannon-bone circumference / TP")
print("  Dactyl-costal        = (HW / BL) x 100")
print("  Transverse pelvic    = (HW / WH) x 100  -- normally rump width / WH")
print("  Longitudinal pelvic  = (HL / WH) x 100  -- normally rump length / WH")
print("  No cannon, rump-width or rump-length measurement appears anywhere in the dataset or Methods.")

print("\n5. Sex")
for b in ("Landim", "Pafúri"):
    ids = [r["Animal_ID"] for r in rows if r["Breed"] == b and r["Sex"] == "M"]
    n = sum(r["Breed"] == b for r in rows)
    print(f"  {b}: males are {', '.join(ids)} -- the last three of {n} animals")
