"""Generate synthetic positives (and negatives) with known seeds, in several formats.

Usage: python benchmark/make_positives.py OUT_DIR
Writes a manifest.json describing what each file should yield.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/out")
OUT.mkdir(parents=True, exist_ok=True)
manifest: dict[str, dict] = {}


def save(fig, name, formats=("pdf",), dpi=300):
    for ext in formats:
        fig.savefig(OUT / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)


# 1. PubPeer Fig. 5 program: seed 42, 16 groups of 400 (300 N(c,3), 80 N(c,6), 10 +U, 10 -U), clipped
order = ["NeuroSTORM", "SwiFT", "TFF", "BrainLM", "Com-brainTF", "LG-GNN", "BNT", "BrainGNN"]
top1 = [93.4, 91.7, 89.8, 90.6, 88.6, 89.1, 85.3, 87.5]
mapc = [92.5, 90.1, 87.3, 88.7, 86.9, 87.5, 82.2, 85.5]
np.random.seed(42)
fig, axs = plt.subplots(1, 2, figsize=(10, 6))
for ax, centres, title in zip(axs, (top1, mapc), ("Top-1 accuracy", "mAP")):
    for i, (model, c) in enumerate(zip(order, centres)):
        v = np.concatenate([np.random.normal(c, 3, 300), np.random.normal(c, 6, 80),
                            c + np.random.uniform(10, 14, 10), c - np.random.uniform(10, 14, 10)])
        v = np.clip(v, 0, 100)
        jitter = np.random.uniform(-0.3, 0.3, 400)          # consumes the same stream, like real code would
        ax.scatter(v, (7 - i) + jitter, s=1.5, color="black")
    ax.set_yticks(range(8)); ax.set_yticklabels(order[::-1]); ax.set_xlabel(title); ax.set_xlim(60, 102)
save(fig, "fig5_seed42", ("pdf", "svg", "png"))
for ext in ("pdf", "svg"):
    manifest[f"fig5_seed42.{ext}"] = {"expect": "hit", "seed": 42, "generator": "numpy_legacy", "max_tier": 1, "min_hits": 10}
manifest["fig5_seed42.png"] = {"expect": "any", "note": "raster: dense overlapping markers, partial recovery expected"}

# 2. PubPeer Fig. 6b program: RandomState(123), uniform mixtures, shuffled, violins + points
rng = np.random.RandomState(123)
probs = {}
for group, n_high in [("Placebo", 17), ("DMT-harmine", 18)]:
    p = np.concatenate([rng.uniform(0.90, 0.99, n_high), rng.uniform(0.01, 0.49, 20 - n_high)])
    rng.shuffle(p)
    probs[group] = p
fig, ax = plt.subplots(figsize=(4, 4))
ax.violinplot([probs["Placebo"], probs["DMT-harmine"]], positions=[0, 1], showmeans=False)
for i, g in enumerate(("Placebo", "DMT-harmine")):
    ax.scatter(np.full(20, i) + np.random.RandomState(5).uniform(-0.08, 0.08, 20), probs[g], s=14, color="k", zorder=3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Placebo", "DMT-harmine"]); ax.set_ylabel("Probability of true class")
save(fig, "fig6b_seed123", ("pdf", "svg"))
for ext in ("pdf", "svg"):
    manifest[f"fig6b_seed123.{ext}"] = {"expect": "hit", "seed": 123, "generator": "numpy_legacy", "max_tier": 2, "kind": "sorted"}

# 3. default_rng(7): 2-D scatter, both axes normal
g = np.random.default_rng(7)
x, y = g.normal(5, 1, 80), g.normal(50, 10, 80)
fig, ax = plt.subplots(); ax.scatter(x, y, s=10); save(fig, "pcg64_seed7", ("pdf",))
manifest["pcg64_seed7.pdf"] = {"expect": "hit", "seed": 7, "generator": "numpy_pcg64", "max_tier": 1}

# 4. python random seed 2024 gauss, plotted as a line with markers
random.seed(2024)
v = [random.gauss(100, 15) for _ in range(60)]
fig, ax = plt.subplots(); ax.plot(range(60), v, "o-", ms=4); save(fig, "pyrandom_seed2024", ("pdf",))
manifest["pyrandom_seed2024.pdf"] = {"expect": "hit", "seed": 2024, "generator": "python_random", "max_tier": 1}

# 5. R set.seed(1) rnorm, written as a 3-decimal CSV through Rscript
try:
    subprocess.run(["Rscript", "--vanilla", "-e",
                    f"set.seed(1); d <- data.frame(id=1:50, value=round(rnorm(50, 10, 2), 3), ctrl=round(runif(50, 0, 1), 3)); "
                    f"write.csv(d, '{OUT / 'r_seed1.csv'}', row.names=FALSE)"], check=True, capture_output=True)
    manifest["r_seed1.csv"] = {"expect": "hit", "seed": 1, "generator": "r_mt", "max_tier": 1}
except Exception as e:  # noqa: BLE001
    print("R unavailable:", e)

# 6. xlsx with rounded seeded columns
np.random.seed(42)
df = pd.DataFrame({"participant": range(1, 31), "accuracy": np.round(np.random.normal(0.85, 0.05, 30), 2),
                   "rt_ms": np.round(np.random.uniform(300, 600, 30), 1)})
df.to_excel(OUT / "xlsx_seed42_rounded.xlsx", index=False)
manifest["xlsx_seed42_rounded.xlsx"] = {"expect": "hit", "seed": 42, "generator": "numpy_legacy", "max_tier": 1}

# 7. sorted before plotting: order lost, sorted matcher should still catch it
np.random.seed(42)
v = np.sort(np.random.normal(70, 8, 40))
fig, ax = plt.subplots(); ax.scatter(range(40), v, s=10); save(fig, "sorted_seed42", ("pdf",))
manifest["sorted_seed42.pdf"] = {"expect": "hit", "seed": 42, "generator": "numpy_legacy", "max_tier": 2, "kind": "sorted"}

# 8a. lognormal on a log axis: log(exp(normal)) is affine in the normal stream, so this IS caught
np.random.seed(77)
v = np.exp(np.random.normal(3, 0.8, 40))
fig, ax = plt.subplots(); ax.scatter(v, np.arange(40), s=10); ax.set_xscale("log"); save(fig, "lognormal_logaxis_seed77", ("pdf",))
manifest["lognormal_logaxis_seed77.pdf"] = {"expect": "hit", "seed": 77, "generator": "numpy_legacy", "max_tier": 1}

# 8b. exp(normal) on a linear axis: non-affine transform of the stream, expected miss (documented limit)
np.random.seed(78)
v = np.exp(np.random.normal(3, 0.8, 40))
fig, ax = plt.subplots(); ax.scatter(v, np.arange(40), s=10); save(fig, "exp_linearaxis_seed78", ("pdf",))
manifest["exp_linearaxis_seed78.pdf"] = {"expect": "miss", "note": "non-affine transform (documented limit)"}

# 8c. reseeding inside the loop: every group is the same stream window, shifted
fig, ax = plt.subplots()
for i, c in enumerate((50, 60, 70, 80)):
    np.random.seed(3)
    ax.scatter(np.random.normal(c, 4, 25), np.full(25, i) + np.random.uniform(-0.2, 0.2, 25), s=8, color="C0")
save(fig, "reseed_per_group_seed3", ("pdf",))
manifest["reseed_per_group_seed3.pdf"] = {"expect": "hit", "seed": 3, "generator": "numpy_legacy", "max_tier": 1, "min_hits": 4}

# 8d. coarse 2-decimal accuracy column (correlation scan path)
np.random.seed(2023)
pd.DataFrame({"subject": range(1, 41), "acc": np.round(np.random.normal(0.81, 0.04, 40), 2)}).to_csv(OUT / "coarse_seed2023.csv", index=False)
manifest["coarse_seed2023.csv"] = {"expect": "hit", "seed": 2023, "generator": "numpy_legacy", "max_tier": 2}

# 8e. trend plus noise: linear regression demo (y = 2.5 x + 10 + normal noise)
x = np.linspace(0, 20, 45)
np.random.seed(42)
y = 2.5 * x + 10 + np.random.normal(0, 3, 45)
fig, ax = plt.subplots(); ax.scatter(x, y, s=10); ax.plot(x, 2.5 * x + 10); save(fig, "trend_linear_seed42", ("pdf",))
manifest["trend_linear_seed42.pdf"] = {"expect": "hit", "seed": 42, "generator": "numpy_legacy", "max_tier": 1, "kind": "trend"}

# 8f. trend plus noise with random x and R-like quadratic dose response, Python random noise
rr = __import__("random")
rr.seed(1234)
xq = np.sort(np.linspace(1, 10, 35))
yq = 0.4 * xq ** 2 - 2 * xq + 5 + np.array([rr.gauss(0, 1.2) for _ in range(35)])
fig, ax = plt.subplots(); ax.plot(xq, yq, "o-"); save(fig, "trend_quadratic_pyrandom1234", ("pdf",))
manifest["trend_quadratic_pyrandom1234.pdf"] = {"expect": "hit", "seed": 1234, "generator": "python_random", "max_tier": 1, "kind": "trend"}

# 8g. MATLAB default state: rng('default') (= seed 0 = MT seed 5489); x = rand(40,1); y = rand(40,1)
rs = np.random.RandomState(5489)
xm, ym = rs.random_sample(40), rs.random_sample(40)
fig, ax = plt.subplots(); ax.scatter(xm, ym, s=10); save(fig, "matlab_default_rand", ("pdf",))
manifest["matlab_default_rand.pdf"] = {"expect": "hit", "seed": 5489, "generator": "numpy_legacy", "max_tier": 1}

# 8h. trend negative: linear trend plus noise from a non-indexed seed
g2 = np.random.default_rng(55555555)
fig, ax = plt.subplots(); ax.scatter(x, 2.5 * x + 10 + g2.normal(0, 3, 45), s=10); save(fig, "negative_trend", ("pdf",))
manifest["negative_trend.pdf"] = {"expect": "miss"}

# 8i. Stata 14+: set seed 2024; generate sbp = round(120 + 15*invnormal(runiform()), 0.1), exported to csv
from rngdetect.generators import stata as _stata
from scipy.special import ndtri as _ndtri
u = _stata.mt64_uniform([2024], 300)[0]
pd.DataFrame({"id": range(1, 301), "sbp": np.round(120 + 15 * _ndtri(u), 1)}).to_csv(OUT / "stata_mt64_seed2024.csv", index=False)
manifest["stata_mt64_seed2024.csv"] = {"expect": "hit", "seed": 2024, "generator": "stata_mt64", "max_tier": 1}

# 8j. Stata 13 or earlier, fresh session (kiss32 launch state): generate score = 10*uniform(), 3 decimals
u = _stata.kiss32_uniform([_stata.LAUNCH_SEED], 200)[0]
pd.DataFrame({"id": range(1, 201), "score": np.round(10 * u, 3)}).to_csv(OUT / "stata_kiss32_launch.csv", index=False)
manifest["stata_kiss32_launch.csv"] = {"expect": "hit", "seed": _stata.LAUNCH_SEED, "generator": "stata_kiss32", "max_tier": 1}

# 8k. raster scatter of 'x' markers in two colours, JPEG (Yuan 2025 Fig. 2 style): RandomState(42),
#     x, y, then uniform marker sizes per group; overlapping crosses, no drawing order
rs = np.random.RandomState(42)
fig, ax = plt.subplots(figsize=(9, 6))
for col, (mx, sx, my, sy) in (("blue", (220, 15, 4, 1)), ("red", (280, 20, 7, 1.5))):
    gx, gy, gu = rs.normal(mx, sx, 100), rs.normal(my, sy, 100), rs.uniform(0, 1, 100)
    ax.scatter(gx, gy, marker="x", c=col, alpha=0.5, s=60 + 120 * gu)
ax.grid(True, ls="--", alpha=0.5)
fig.savefig(OUT / "jpeg_xmarkers_seed42.jpg", dpi=200, pil_kwargs={"quality": 85})
plt.close(fig)
manifest["jpeg_xmarkers_seed42.jpg"] = {"expect": "hit", "seed": 42, "generator": "numpy_legacy", "max_tier": 2, "kind": "paired"}

# 8l. same figure from a seed outside the index
rs = np.random.RandomState(31337)
fig, ax = plt.subplots(figsize=(9, 6))
for col, (mx, sx, my, sy) in (("blue", (220, 15, 4, 1)), ("red", (280, 20, 7, 1.5))):
    ax.scatter(rs.normal(mx, sx, 100), rs.normal(my, sy, 100), marker="x", c=col, alpha=0.5, s=60 + 120 * rs.uniform(0, 1, 100))
ax.grid(True, ls="--", alpha=0.5)
fig.savefig(OUT / "negative_jpeg_xmarkers.jpg", dpi=200, pil_kwargs={"quality": 85})
plt.close(fig)
manifest["negative_jpeg_xmarkers.jpg"] = {"expect": "miss"}

# 9. negatives: non-indexed seed / heavy-tailed real-looking data
g = np.random.default_rng(987654321)
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
for i in range(4):
    axs[0].scatter(g.normal(60 + 5 * i, 6, 50), np.full(50, i) + g.uniform(-0.3, 0.3, 50), s=8)
axs[1].scatter(g.standard_t(3, 200), g.standard_t(3, 200), s=6)
save(fig, "negative_strip_scatter", ("pdf", "svg", "png"))
for ext in ("pdf", "svg", "png"):
    manifest[f"negative_strip_scatter.{ext}"] = {"expect": "miss"}
pd.DataFrame({"a": np.round(g.normal(0, 1, 200), 3), "b": np.round(g.uniform(0, 1, 200), 3),
              "c": np.round(g.gamma(2, 2, 200), 2)}).to_excel(OUT / "negative_table.xlsx", index=False)
manifest["negative_table.xlsx"] = {"expect": "miss"}

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"wrote {len(manifest)} cases to {OUT}")
