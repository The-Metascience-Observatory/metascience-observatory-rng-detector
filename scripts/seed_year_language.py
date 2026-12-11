"""Per-paper year, programming language and seeds for every paper in the RNG screen projects.
Writes runs/rng_papers_year_language.csv. Language rules:
  python    - NumPy normal/PCG64 streams or Python's random module (MATLAB cannot emit these)
  matlab    - MATLAB generators, or the seed-5489 uniform stream (MATLAB rng(0)/default rand)
  ambiguous - only NumPy legacy uniform at a seed other than 5489: np.random.seed(s); uniform
              and MATLAB rng(s); rand give the same numbers, so the language is not known
  r, stata  - their own generators
A paper with several languages is assigned python > matlab > ambiguous > r > stata."""
import json, glob, os, csv, collections
P = "/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers"
BUCKETS = {"": "top_level", "likely_innocent": "likely_innocent", "screen_artefacts": "screen_artefact"}
ORDER = ["python", "matlab", "ambiguous", "r", "stata"]

def lang(gen, seed):
    fam = gen.split(":")[0]
    if fam in ("numpy_pcg64", "python_random"): return "python"
    if fam == "numpy_legacy":
        if gen.startswith("numpy_legacy:uniform"): return "matlab" if seed == 5489 else "ambiguous"
        return "python"
    if fam.startswith("matlab"): return "matlab"
    if fam == "r_mt": return "r"
    if fam.startswith("stata"): return "stata"
    return "other"

rows = []
for proj in ("rng_europepmc_screen", "rng_europepmc_screen_pdfs"):
    for sub, b in BUCKETS.items():
        for f in glob.glob(os.path.join(P, proj, sub, "*", "forensic_review_rng", "findings.v2.json")):
            d = os.path.dirname(os.path.dirname(f))
            try: meta = json.load(open(os.path.join(d, "metadata.json")))
            except Exception: meta = {}
            langs, seeds, py_seeds = set(), set(), set()
            for x in json.load(open(f)).get("findings", []):
                if x.get("producer", "rng_track") != "rng_track": continue
                i = x.get("inputs") or {}
                if i.get("seed") is None or not i.get("generator"): continue
                l = lang(i["generator"], i["seed"]); langs.add(l); seeds.add(i["seed"])
                if l in ("python", "ambiguous"): py_seeds.add(i["seed"])
            if not langs: continue
            main = next(l for l in ORDER + ["other"] if l in langs)
            rows.append(dict(paper=os.path.basename(d), project=proj, bucket=b, year=meta.get("year"),
                             journal=meta.get("journal_normalized") or meta.get("journal"),
                             language=main, languages=";".join(sorted(langs)),
                             seeds=";".join(map(str, sorted(seeds))), python_seeds=";".join(map(str, sorted(py_seeds)))))
out = "runs/rng_papers_year_language.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "papers ->", out)
print(collections.Counter(r["language"] for r in rows))
print("no year:", sum(1 for r in rows if not r["year"]))
t = collections.defaultdict(collections.Counter)
for r in rows: t[r["year"]][r["language"]] += 1
for y in sorted(t, key=lambda y: (y is None, y or 0)): print(y, dict(t[y]))
