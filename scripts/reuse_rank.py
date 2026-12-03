"""Rank the data-reuse pairs worth an agent's reading (after scripts/reuse_classify.py).

usage: python scripts/reuse_rank.py SCAN_DIR [--hub 4]

Keeps pairs labelled `different` with no shared author and both author lists known, then adds:
  earlier / later     which paper was published first (PMC citation date; ties: the lower PMCID)
  cites               the later paper's reference list names the earlier one (DOI, PMID or PMCID in
                      the mirrored JATS XML): the shared values are most likely quoted results
  hub_degree          the most partners either paper has among these pairs; papers with --hub or more
                      are templates, maps, or a cluster to be read as a cluster, listed apart
  table_seqs / figure_seqs   shared sequences from PDF tables and from plotted figure data
  journal_graphic     figure-only pair in one journal: most often a journal's own vector graphic; ranked late
  score               shared sequences (tables count 1, figure series 1.5) times log2(longest n);
                      cited pairs and hubs rank after the rest
Writes SCAN_DIR/candidates.csv (ranked) and SCAN_DIR/hub_clusters.csv.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import reuse_classify as rc  # noqa: E402

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                      "nov", "dec"], 1)}


def pub_date(pmcid_v: str) -> tuple:
    c = rc.record(pmcid_v).get("citation", "")
    m = re.search(r"\.\s(\d{4})(?:\s([A-Z][a-z]{2}))?(?:\s(\d{1,2}))?", c)
    if not m:
        return (9999, 13, 32)
    return (int(m[1]), MONTHS.get((m[2] or "").lower(), 13), int(m[3] or 32))


def ids_of(pmcid_v: str) -> set[str]:
    r = rc.record(pmcid_v)
    out = {pmcid_v.split(".")[0].lower()}
    if r.get("doi"):
        out.add(r["doi"].lower())
    if r.get("pmid") and r["pmid"] != "None":
        out.add(str(r["pmid"]))
    return out


_REFS: dict[str, set] = {}


def refs_of(pmcid_v: str) -> set[str]:
    if pmcid_v not in _REFS:
        p = rc._dir(pmcid_v) / f"{pmcid_v}.xml"
        try:
            x = p.read_text(errors="ignore")
        except OSError:
            x = ""
        back = x[x.find("<back"):] if "<back" in x else x
        found = {m.lower().strip() for m in re.findall(r"<pub-id[^>]*>([^<]+)</pub-id>", back)}
        found |= {m.lower() for m in re.findall(r"10\.\d{4,9}/[^\s<\"]+", back)}
        _REFS[pmcid_v] = {f.rstrip(".") for f in found}
    return _REFS[pmcid_v]


def seq_kinds(where: str) -> tuple[int, int]:
    t = len(re.findall(r"column", where))
    f = len(re.findall(r"\b[xy]\b", where))
    return t, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_dir", type=Path)
    ap.add_argument("--hub", type=int, default=4)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.scan_dir / "pairs_classified.csv"))
            if r["label"] == "different" and r["n_shared_authors"] == "0"
            and r["n_authors_a"] not in ("", "0") and r["n_authors_b"] not in ("", "0")]
    deg = collections.Counter()
    for r in rows:
        deg.update([r["paper_a"], r["paper_b"]])
    # kinds of every shared sequence per pair, from groups.jsonl
    kinds = collections.defaultdict(lambda: [0, 0])
    want = {(r["paper_a"], r["paper_b"]) for r in rows}
    for line in open(a.scan_dir / "groups.jsonl"):
        g = json.loads(line)
        by = collections.defaultdict(set)
        for x in g["rows"]:
            by[x["pmcid"]].add(x["kind"])
        ps = sorted(by)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                k = (ps[i], ps[j])
                if k in want:
                    kinds[k][0 if "pdf_table" in by[ps[i]] | by[ps[j]] else 1] += 1
    out = []
    for r in rows:
        a_, b_ = r["paper_a"], r["paper_b"]
        early, late = sorted([a_, b_], key=lambda p: (pub_date(p), int(re.sub(r"\D", "", p.split(".")[0]))))
        cites = bool(ids_of(early) & refs_of(late))
        t, f = kinds[(a_, b_)]
        hub = max(deg[a_], deg[b_])
        ja, jb = rc.pages(a_), rc.pages(b_)
        same_journal = bool(ja and jb and ja[0] == jb[0])
        journal_graphic = same_journal and t == 0 and f > 0
        score = (t + 1.5 * f) * math.log2(max(int(r["max_n"]), 2))
        out.append({**{k: r[k] for k in ("paper_a", "paper_b", "shared_sequences", "max_n", "keys", "where")},
                    "earlier": early, "later": late, "date_earlier": "-".join(map(str, pub_date(early))),
                    "date_later": "-".join(map(str, pub_date(late))), "cites": cites, "hub_degree": hub,
                    "same_journal": same_journal, "journal_graphic": journal_graphic,
                    "table_seqs": t, "figure_seqs": f, "score": round(score, 1),
                    "title_earlier": r["title_a"] if early == a_ else r["title_b"],
                    "title_later": r["title_b"] if early == a_ else r["title_a"],
                    "doi_earlier": r["doi_a"] if early == a_ else r["doi_b"],
                    "doi_later": r["doi_b"] if early == a_ else r["doi_a"]})
    # figure-only pairs after table pairs: in the 20-pair test all 9 were drawings (maps, ideograms,
    # clip-art, pathway diagrams), not plotted data
    out.sort(key=lambda x: (x["hub_degree"] >= a.hub, x["cites"], x["journal_graphic"], x["table_seqs"] == 0,
                            -x["score"]))
    with open(a.scan_dir / "candidates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # hub clusters: connected components of the hub papers' pairs
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for x in out:
        if x["hub_degree"] >= a.hub:
            parent[find(x["paper_a"])] = find(x["paper_b"])
    comps = collections.defaultdict(set)
    for p in list(parent):
        comps[find(p)].add(p)
    with open(a.scan_dir / "hub_clusters.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["papers", "n_papers", "example_titles"])
        for c in sorted(comps.values(), key=len, reverse=True):
            ps = sorted(c)
            w.writerow([" ".join(ps), len(ps), " | ".join(rc.record(p).get("title", "")[:60] for p in ps[:4])])
    n_main = sum(1 for x in out if x["hub_degree"] < a.hub and not x["cites"] and not x["journal_graphic"])
    print(f"{len(out)} pairs: {n_main} ranked first (not hub, not cited, not a journal graphic), "
          f"{sum(1 for x in out if x['cites'])} cite the earlier paper, "
          f"{sum(1 for x in out if x['hub_degree'] >= a.hub)} in hub clusters ({len(comps)} clusters)")


if __name__ == "__main__":
    main()
