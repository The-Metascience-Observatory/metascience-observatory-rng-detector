import json, os, glob, collections, csv
P = "/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers"
BUCKETS = {"": "top_level", "likely_innocent": "likely_innocent", "screen_artefacts": "screen_artefact"}
papers = collections.defaultdict(lambda: collections.defaultdict(set))   # bucket -> seed -> paper ids
finds = collections.defaultdict(collections.Counter)                    # bucket -> seed -> findings
gens = collections.defaultdict(collections.Counter)                     # seed -> generator family
npapers = collections.Counter(); noseed = collections.Counter()
for proj in ("rng_europepmc_screen", "rng_europepmc_screen_pdfs"):
    for sub, b in BUCKETS.items():
        root = os.path.join(P, proj, sub)
        for f in glob.glob(os.path.join(root, "*", "forensic_review_rng", "findings.v2.json")):
            pid = os.path.basename(os.path.dirname(os.path.dirname(f)))
            try: d = json.load(open(f))
            except Exception: continue
            fs = [x for x in d.get("findings", []) if x.get("producer", "rng_track") == "rng_track"]
            seeds = set()
            for x in fs:
                s = (x.get("inputs") or {}).get("seed")
                if s is None: continue
                seeds.add(s); finds[b][s] += 1
                gens[s][str((x.get("inputs") or {}).get("generator", "")).split(":")[0]] += 1
            npapers[b] += 1
            if not seeds: noseed[b] += 1
            for s in seeds: papers[b][s].add(pid)
allseeds = set().union(*[set(v) for v in papers.values()])
tot = lambda s: sum(len(papers[b][s]) for b in BUCKETS.values())
rows = sorted(allseeds, key=lambda s: (-tot(s), -len(papers["top_level"][s]), s))
out = "/tmp/claude-1000/s/836970923272/scratchpad/seed_histogram.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["seed", "papers_total", "papers_top_level", "papers_likely_innocent", "papers_screen_artefact", "findings_top_level", "findings_likely_innocent", "findings_screen_artefact", "generators"])
    for s in rows:
        w.writerow([s, tot(s)] + [len(papers[b][s]) for b in BUCKETS.values()] + [finds[b][s] for b in BUCKETS.values()] + [";".join(f"{g}:{c}" for g, c in gens[s].most_common())])
print("papers per bucket", dict(npapers), "no-seed papers", dict(noseed), "distinct seeds", len(allseeds))
print(f"{'seed':>12} {'total':>5} {'top':>4} {'innoc':>5} {'artef':>5}  generators (findings)")
for s in rows[:45]:
    print(f"{s:>12} {tot(s):>5} {len(papers['top_level'][s]):>4} {len(papers['likely_innocent'][s]):>5} {len(papers['screen_artefact'][s]):>5}  " + ", ".join(f"{g} {c}" for g, c in gens[s].most_common(3)))
lt = collections.Counter("0-1023" if isinstance(s,int) and 0 <= s <= 1023 else "special" for s in allseeds)
print("seed ranges (distinct seeds):", dict(lt))
for b in BUCKETS.values():
    c = collections.Counter()
    for s, ps in papers[b].items(): c["0-9" if 0<=s<=9 else "10-1023" if s<=1023 else "special"] += len(ps)
    print(b, "paper-seed pairs by range:", dict(c))
