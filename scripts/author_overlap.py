"""Shared authors across the rng_europepmc_screen paper folders.

usage: python scripts/author_overlap.py SCREEN_DIR [SCREEN_DIR ...] OUT_DIR [--cats ABC] [--skip-group NAME ...]

Several screen projects can be given at once (for example rng_europepmc_screen and
rng_europepmc_screen_pdfs); folders are then named <project>/<folder>. --cats keeps only papers
whose category is one of the letters given; --skip-group leaves out a grouped folder (for
example screen_artefacts).

Reads every paper folder (top level and grouped folders such as likely_innocent/; symlinks
skipped), takes its category from rng_triage.md (else the phase 1 table review, else
"untriaged"), fetches each paper's OpenAlex authorships by DOI (cached in OUT_DIR), and treats
two authorships as the same person when they share an OpenAlex author id or ORCID, or the same
full name at the same institution (OpenAlex sometimes splits one person over several ids).
Papers linked by a shared person form a cluster. Name-only matches (same initial and family
name) are NOT merged: for common names they are almost always different people.

Writes OUT_DIR/author_clusters.json and prints the clusters.
"""
import collections
import csv
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1] / "runs" / "europepmc_tables_v2_review.csv"


def folders(screen: Path):
    for d in sorted(screen.iterdir()):
        if d.is_symlink() or not d.is_dir():
            continue
        if (d / "metadata.json").exists():
            yield d
        else:                                             # a group folder (likely_innocent/, ...)
            for e in sorted(d.iterdir()):
                if e.is_dir() and not e.is_symlink() and (e / "metadata.json").exists():
                    yield e


def full(name: str) -> list[str]:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z]+", s)


def main():
    args, cats, skip = [], None, set()
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--cats":
            cats = set(next(it).upper())
        elif a == "--skip-group":
            skip.add(next(it))
        else:
            args.append(a)
    screens, out = [Path(a) for a in args[:-1]], Path(args[-1])
    multi = len(screens) > 1
    out.mkdir(parents=True, exist_ok=True)
    rev = {r["pmcid"]: r["category"][0] for r in csv.DictReader(open(REVIEW))} if REVIEW.exists() else {}
    papers = []
    for screen, d in ((s, d) for s in screens for d in folders(s)):
        if d.parent != screen and d.parent.name in skip:
            continue
        md = json.loads((d / "metadata.json").read_text())
        t = (d / "rng_triage.md").read_text() if (d / "rng_triage.md").exists() else ""
        m = re.search(r"^\**Category\**:?\**\s*([ABC])", t, re.M | re.I)
        cat, src = (m.group(1), "triage note") if m else (None, None)
        xml = next(d.glob("*.xml"), None)
        pmcid = ""
        if xml:
            p = re.search(r'pub-id-type="pmcid"[^>]*>\s*(?:PMC)?(\d+)', xml.read_text(errors="replace")[:20000])
            pmcid = f"PMC{p.group(1)}" if p else ""
        if not cat and rev.get(pmcid):
            cat, src = rev[pmcid], "table review"
        repo = next((x.name for x in d.iterdir() if x.is_dir() and (x / ".git").exists()), "")
        if not cat and repo:
            cat, src = "C", "case repo"
        if cats and (cat or "") not in cats:
            continue
        papers.append(dict(folder=f"{screen.name}/{d.name}" if multi else d.name, group=d.parent.name if d.parent != screen else "", pmcid=pmcid,
                           cat=cat or "untriaged", src=src or "", repo=repo,
                           doi=md.get("doi") or d.name.replace("--", "/"), year=md.get("year"),
                           journal=md.get("journal"), title=md.get("title")))

    cache_f = out / "openalex_works.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    for p in papers:
        if p["doi"] in cache and "error" not in cache[p["doi"]]:
            continue
        url = "https://api.openalex.org/works/doi:" + urllib.parse.quote(p["doi"].lower(), safe="/")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rngdetect-author-overlap/0.1"})
            cache[p["doi"]] = json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:  # noqa: BLE001
            cache[p["doi"]] = {"error": str(e)}
        time.sleep(0.12)
    cache_f.write_text(json.dumps(cache))

    recs = []      # (folder, author id, name key, institutions, display name, orcid)
    for p in papers:
        for a in cache.get(p["doi"], {}).get("authorships") or []:
            au = a.get("author") or {}
            f = full(au.get("display_name") or "")
            recs.append((p["folder"], au.get("id"), f"{f[0]} {f[-1]}" if len(f) >= 2 else " ".join(f),
                         {i.get("display_name", "") for i in a.get("institutions") or []},
                         au.get("display_name", ""), au.get("orcid")))
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    idx = collections.defaultdict(list)
    for i, r in enumerate(recs):
        if r[1]:
            idx[("id", r[1])].append(i)
        if r[5]:
            idx[("orcid", r[5])].append(i)
        for inst in r[3]:
            if inst and len(r[2].split()) == 2:
                idx[("ni", r[2], inst)].append(i)
    for v in idx.values():
        for j in v[1:]:
            parent[find(j)] = find(v[0])
    people = collections.defaultdict(list)
    for i, r in enumerate(recs):
        people[find(i)].append(r)
    shared = [v for v in people.values() if len({r[0] for r in v}) > 1]

    pp = {p["folder"]: p["folder"] for p in papers}

    def pf(x):
        while pp[x] != x:
            x = pp[x]
        return x
    for v in shared:
        fs = sorted({r[0] for r in v})
        for f in fs[1:]:
            pp[pf(f)] = pf(fs[0])
    groups = collections.defaultdict(set)
    for f in pp:
        groups[pf(f)].add(f)
    meta = {p["folder"]: p for p in papers}
    clusters = []
    for c in sorted([c for c in groups.values() if len(c) > 1], key=len, reverse=True):
        ppl = sorted([v for v in shared if {r[0] for r in v} & c], key=lambda v: -len({r[0] for r in v}))
        clusters.append({
            "papers": [meta[f] for f in sorted(c, key=lambda f: (meta[f]["cat"], str(meta[f]["year"])))],
            "shared_people": [{"name": v[0][4], "n_papers": len({r[0] for r in v}),
                               "orcid": next((r[5] for r in v if r[5]), None),
                               "institutions": sorted(set().union(*[r[3] for r in v]))[:3],
                               "papers": sorted({r[0] for r in v})} for v in ppl]})
    errors = [p["doi"] for p in papers if "error" in cache.get(p["doi"], {})]
    json.dump({"n_papers": len(papers), "categories": collections.Counter(p["cat"] for p in papers),
               "openalex_errors": errors, "clusters": clusters}, open(out / "author_clusters.json", "w"), indent=1)
    print(f"{len(papers)} papers {dict(collections.Counter(p['cat'] for p in papers))}; OpenAlex errors: {len(errors)}")
    print(f"{len(clusters)} clusters covering {sum(len(c['papers']) for c in clusters)} papers\n")
    for k, c in enumerate(clusters, 1):
        cats = collections.Counter(p["cat"] for p in c["papers"])
        inst = c["shared_people"][0]["institutions"][:1]
        top = ", ".join(f"{s['name']} ({s['n_papers']})" for s in c["shared_people"][:4])
        print(f"{k}. {len(c['papers'])} papers [{', '.join(f'{n} {x}' for x, n in sorted(cats.items()))}; "
              f"{sum(1 for p in c['papers'] if p['repo'])} repos] {inst[0] if inst else ''} | {top}")
        for p in c["papers"]:
            print(f"     {p['cat']:9} {p['year']} | {p['journal']} | https://doi.org/{p['doi']}"
                  f"{' | repo' if p['repo'] else ''}{' | ' + p['group'] if p['group'] else ''}")


if __name__ == "__main__":
    main()
