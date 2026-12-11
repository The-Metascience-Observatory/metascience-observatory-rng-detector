"""Two charts from runs/rng_papers_year_language.csv (scripts/seed_year_language.py):
runs/language_by_year.png  - flagged papers per year by language
runs/python_seed42_by_year.png - Python/NumPy papers per year, seed 42 vs other seeds"""
import csv, collections, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = list(csv.DictReader(open("runs/rng_papers_year_language.csv")))
TOP = "--top-level" in sys.argv          # top-level papers only (not likely_innocent / screen_artefact)
if TOP: rows = [r for r in rows if r["bucket"] == "top_level"]
SUF = "_toplevel" if TOP else ""
WHO = "top-level papers" if TOP else "papers"
YEARS = ["≤2020", "2021", "2022", "2023", "2024", "2025", "2026"]
yb = lambda y: "≤2020" if int(y) <= 2020 else str(y)

def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    ax.set_xticks(range(len(YEARS))); ax.set_xticklabels(YEARS, fontsize=12, fontweight="bold")
    ax.axvline(2.5, ls="--", color="#333", lw=1.5)

def chatgpt(ax, ytop):
    ax.text(2.6, ytop, "ChatGPT\n(Nov 2022)", fontsize=11, fontweight="bold", va="top")

# ---- chart 1: language by year
CATS = [("python", "Python / NumPy", "#d62728", None),
        ("ambiguous", "NumPy or MATLAB (uniform only)", "#f0a8a8", "//"),
        ("matlab", "MATLAB", "#6b8fb5", None),
        ("r", "R", "#9aa5ad", None),
        ("stata", "Stata", "#d5d9dc", None)]
t = collections.defaultdict(collections.Counter)
for r in rows: t[yb(r["year"])][r["language"]] += 1
fig, ax = plt.subplots(figsize=(11, 6))
bottom = [0] * len(YEARS)
for key, lab, col, hatch in CATS:
    v = [t[y][key] for y in YEARS]
    ax.bar(range(len(YEARS)), v, 0.62, bottom=bottom, color=col, label=lab, hatch=hatch, edgecolor="white", linewidth=1)
    bottom = [b + x for b, x in zip(bottom, v)]
for i, y in enumerate(YEARS):
    tot = sum(t[y].values()); py = t[y]["python"]
    if y in ("2024", "2025", "2026"):
        ax.text(i, tot + 4, f"{100*py/tot:.0f}%" + (" Python" if y == "2026" else ""), ha="center",
                color="#b22222", fontsize=13, fontweight="bold")
    print(y, tot, dict(t[y]), f"python {100*py/tot:.1f}%", f"python+ambiguous {100*(py+t[y]['ambiguous'])/tot:.1f}%")
pre = [r for r in rows if int(r["year"]) <= 2022]
ppre = sum(r["language"] == "python" for r in pre)
mpre = sum(r["language"] == "matlab" for r in pre)
ax.annotate(f"≤2022: {100*ppre/len(pre):.1f}% Python\n({100*mpre/len(pre):.0f}% MATLAB)", xy=(1, sum(t["2021"].values()) + 2),
            xytext=(0.2, max(sum(t[y].values()) for y in YEARS) * 0.72), fontsize=11, fontweight="bold", color="#333",
            arrowprops=dict(arrowstyle="->", color="#666", lw=1.5))
style(ax); chatgpt(ax, max(bottom) * 0.98)
ax.set_ylabel("Flagged papers per year", fontsize=12, fontweight="bold")
ax.set_ylim(0, max(bottom) * 1.12)
ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=10.5)
ax.text(1.0, -0.1, f"Source: rngdetect Europe PMC screen (Dec 2026), N = {len(rows)} {WHO}; 2026 is a partial year",
        transform=ax.transAxes, ha="right", fontsize=9, color="#777")
plt.tight_layout(); plt.savefig(f"runs/language_by_year{SUF}.png", dpi=150); plt.close()
print("pre-2022", ppre, "of", len(pre), "matlab", mpre)

# ---- chart 2: Python only, seed 42 vs other
py = [r for r in rows if r["language"] == "python"]
s42 = collections.Counter(); oth = collections.Counter()
for r in py:
    (s42 if "42" in r["python_seeds"].split(";") else oth)[yb(r["year"])] += 1
fig, ax = plt.subplots(figsize=(11, 6))
a = [s42[y] for y in YEARS]; b = [oth[y] for y in YEARS]
ax.bar(range(len(YEARS)), a, 0.62, color="#d62728", label="seed 42", edgecolor="white")
ax.bar(range(len(YEARS)), b, 0.62, bottom=a, color="#f4a3a3", label="other seeds", edgecolor="white")
for i, y in enumerate(YEARS):
    tot = a[i] + b[i]
    if tot >= 5: ax.text(i, tot + 2, f"{100*a[i]/tot:.0f}% seed 42", ha="center", color="#b22222", fontsize=12, fontweight="bold")
    elif tot: ax.text(i, tot + 2, f"{a[i]} of {tot}", ha="center", color="#555", fontsize=10)
    print(y, "42:", a[i], "other:", b[i])
style(ax); chatgpt(ax, max(x + z for x, z in zip(a, b)) * 0.98)
ax.set_ylabel("Python / NumPy papers per year", fontsize=12, fontweight="bold")
ax.set_ylim(0, max(x + z for x, z in zip(a, b)) * 1.12)
ax.legend(loc="upper left", frameon=False, fontsize=11)
ax.text(1.0, -0.1, f"Source: rngdetect Europe PMC screen (Dec 2026), N = {len(py)} Python {WHO}; 2026 is a partial year",
        transform=ax.transAxes, ha="right", fontsize=9, color="#777")
plt.tight_layout(); plt.savefig(f"runs/python_seed42_by_year{SUF}.png", dpi=150); plt.close()
