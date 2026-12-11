"""Horizontal bar chart of how many papers each seed appears in, seeds with equal counts on one bar.
MATLAB's default (rng(0)/rng('default'), MT19937 seed 5489 internally) is one bar: every seed-5489 match
plus MATLAB randn (matlab:normal) matches at seed 0. --top-level: top-level papers only."""
import json, glob, os, sys, collections, textwrap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers"
TOP = "--top-level" in sys.argv
SUBS = [""] if TOP else ["", "likely_innocent", "screen_artefacts"]
MD = "MATLAB default (0, 5489 internally)"
papers = collections.defaultdict(set)
for proj in ("rng_europepmc_screen", "rng_europepmc_screen_pdfs"):
    for sub in SUBS:
        for f in glob.glob(os.path.join(P, proj, sub, "*", "forensic_review_rng", "findings.v2.json")):
            pid = f.split("/")[-3]
            for x in json.load(open(f)).get("findings", []):
                if x.get("producer", "rng_track") != "rng_track": continue
                i = x.get("inputs") or {}; s = i.get("seed"); g = i.get("generator", "")
                if s is None: continue
                papers[MD if s == 5489 or (s == 0 and g.startswith("matlab:")) else s].add(pid)
cnt = {k: len(v) for k, v in papers.items()}
g = collections.defaultdict(list)
for k, c in cnt.items(): g[c].append(k)
counts = sorted(g, reverse=True)
srt = lambda ks: sorted(ks, key=lambda k: (isinstance(k, str), k if isinstance(k, int) else 0))
labels = ["\n".join(textwrap.wrap(", ".join(map(str, srt(g[c]))) if len(g[c]) <= 40 else f"{len(g[c])} other seeds", 70)) for c in counts]
fig, ax = plt.subplots(figsize=(11, 0.55*len(counts) + 0.25*sum(l.count("\n") for l in labels) + 1.0))
y = range(len(counts))
ax.barh(y, counts, color="#4a6fa5")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
for i, c in enumerate(counts): ax.text(c + max(counts)*0.007, i, str(c), va="center", fontsize=8)
ax.set_xlabel(("top-level papers" if TOP else "papers") + " with a detection at this seed")
ax.set_xlim(0, max(counts)*1.1)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f"runs/seed_frequency{'_toplevel' if TOP else ''}.png", dpi=150)
print(len(set().union(*papers.values())), "papers,", len(cnt), "seeds")
for c in counts: print(c, srt(g[c])[:8], len(g[c]))
