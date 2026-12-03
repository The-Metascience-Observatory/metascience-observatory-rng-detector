"""Label the pairs of scripts/reuse_scan.py so the innocent kinds of reuse can be set aside.

usage: python scripts/reuse_classify.py SCAN_DIR

Reads SCAN_DIR/pairs.csv; writes SCAN_DIR/pairs_classified.csv with, per pair:
  label    correction   one is a correction / erratum / corrigendum / retraction / expression of concern
           same_work    titles nearly the same (preprint and journal version, translation, reprint)
           shared_pages same journal volume, overlapping or touching pages (letters on one page)
           front_matter cover, contents, highlights, news, meeting notices, editorials of the journal
           different    none of these: the pairs worth reading
  shared_authors        authors in both papers (family name + first initial, from the mirrored JATS XML)
  cites                 a_cites_b / b_cites_a / both: one paper's reference list holds the other's DOI, PMID
                        or PMCID (reuse that is credited)
  public_hint           words in the titles or the matched sheets that name a public source (TCGA, GEO series,
                        Mendelian randomization, GWAS, UK Biobank, ...): the shared values are probably public data
  retracted_a/_b        the record's is_retracted flag
Read-only on the mirror.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
CORRECTION = re.compile(r"\b(correction|erratum|errata|corrigendum|corrigenda|retraction|retracted|"
                        r"expression of concern|addendum|amendment)\b", re.I)
FRONT = re.compile(r"\b(cover|contents|highlights|news|meeting|exhibit|conference|congress|symposium|"
                   r"abstracts|proceedings|announcement|editorial board|masthead|in this issue|"
                   r"inside the|calendar|barcode|issue information|front matter|back matter)\b", re.I)


def _norm(t: str) -> list[str]:
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", t)


def title_similar(a: str, b: str) -> bool:
    ta, tb = set(_norm(a)), set(_norm(b))
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.6 or " ".join(_norm(a)) in " ".join(_norm(b)) or \
        " ".join(_norm(b)) in " ".join(_norm(a))


def _dir(pmcid_v: str) -> Path:
    pid = pmcid_v.split(".")[0]
    return MIRROR / pid[:5] / pid[:7] / pmcid_v


@lru_cache(maxsize=None)
def authors(pmcid_v: str) -> frozenset:
    p = _dir(pmcid_v) / f"{pmcid_v}.xml"
    out = set()
    try:
        for _, el in ET.iterparse(p, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "contrib" and el.get("contrib-type", "author") == "author":
                sn = el.find(".//surname")
                gn = el.find(".//given-names")
                if sn is not None and sn.text:
                    fam = " ".join(_norm(sn.text))
                    ini = _norm(gn.text)[0][0] if gn is not None and gn.text and _norm(gn.text) else ""
                    out.add(f"{fam} {ini}".strip())
            elif tag in ("body", "back"):
                break
    except Exception:
        pass
    return frozenset(out)


CITE = re.compile(r"^(?P<j>[^.]+(?:\.[^.;]*?)?)\.\s.*?;(?P<vol>[^:(]+)(?:\([^)]*\))?:(?P<p1>[A-Za-z]?\d+)(?:[–-](?P<p2>[A-Za-z]?\d+))?")


@lru_cache(maxsize=None)
def record(pmcid_v: str) -> dict:
    try:
        return json.loads((_dir(pmcid_v) / f"{pmcid_v}.metadata.json").read_text())
    except Exception:
        return {}


def pages(pmcid_v: str):
    """(journal, volume, first page, last page) from the record's citation, else None."""
    c = record(pmcid_v).get("citation", "")
    m = CITE.match(c)
    if not m:
        return None
    try:
        num = lambda x: int(re.sub(r"\D", "", x))
        p1 = num(m["p1"])
        p2 = m["p2"]
        if p2:
            p2n = num(p2)
            if p2n < p1:                     # "4867–75"
                s1 = str(p1)
                p2n = int(s1[:len(s1) - len(str(p2n))] + str(p2n))
        else:
            p2n = p1
    except ValueError:
        return None
    return m["j"].strip(), m["vol"].strip(), p1, p2n


def shared_pages(a: str, b: str) -> bool:
    """Same journal and volume and page ranges that overlap or touch: letters printed on one
    page, so each PDF holds part of the other."""
    pa, pb = pages(a), pages(b)
    if not pa or not pb or pa[:2] != pb[:2]:
        return False
    return pa[2] <= pb[3] + 1 and pb[2] <= pa[3] + 1


PUBID = re.compile(rb'<pub-id[^>]*>\s*([^<\s]+)')
PUBLIC = re.compile(r"\b(TCGA|GTEx|GSE\d+|GEO|CCLE|GDSC|METABRIC|ICGC|CPTAC|UK ?Biobank|FinnGen|GWAS|"
                    r"Mendelian|TargetScan|miRDB|KEGG|STRING|DrugBank|NHANES|SEER|MIMIC|ImmPort|Exp_FE_TOS)\b|"
                    r"\b(bioinformatic|public(ly)? (available )?data(base|set)s?|pan-cancer|prognos\w+ (model|signature))", re.I)


@lru_cache(maxsize=None)
def cited_ids(pmcid_v: str) -> frozenset:
    """The DOIs, PMIDs and PMCIDs in the paper's reference list (lower case)."""
    try:
        raw = (_dir(pmcid_v) / f"{pmcid_v}.xml").read_bytes()
    except Exception:
        return frozenset()
    i = raw.find(b"<ref-list")
    return frozenset(m.decode("utf8", "ignore").lower() for m in PUBID.findall(raw[i:] if i >= 0 else b""))


def own_ids(pmcid_v: str) -> set:
    r = record(pmcid_v)
    ids = {str(r.get(k, "")).lower() for k in ("doi", "pmid")} | {pmcid_v.split(".")[0].lower()}
    return {x for x in ids if x and x != "none"}


def cites(a: str, b: str) -> str:
    ab, ba = bool(cited_ids(a) & own_ids(b)), bool(cited_ids(b) & own_ids(a))
    return "both" if ab and ba else "a_cites_b" if ab else "b_cites_a" if ba else ""


@lru_cache(maxsize=None)
def retracted(pmcid_v: str) -> str:
    try:
        return json.loads((_dir(pmcid_v) / f"{pmcid_v}.metadata.json").read_text()).get("is_retracted", "")
    except Exception:
        return ""


def main():
    d = Path(sys.argv[1])
    rows = list(csv.DictReader(open(d / "pairs.csv")))
    for r in rows:
        ta, tb = r["title_a"], r["title_b"]
        if CORRECTION.search(ta) or CORRECTION.search(tb):
            r["label"] = "correction"
        elif title_similar(ta, tb):
            r["label"] = "same_work"
        elif FRONT.search(ta) or FRONT.search(tb):
            r["label"] = "front_matter"
        elif shared_pages(r["paper_a"], r["paper_b"]):
            r["label"] = "shared_pages"
        else:
            r["label"] = "different"
        if r["label"] == "different":
            sa = authors(r["paper_a"]) & authors(r["paper_b"])
            r["shared_authors"] = "; ".join(sorted(sa))
            r["n_shared_authors"] = len(sa)
            r["n_authors_a"], r["n_authors_b"] = len(authors(r["paper_a"])), len(authors(r["paper_b"]))
            r["cites"] = cites(r["paper_a"], r["paper_b"])
            r["public_hint"] = "; ".join(sorted({m.group(0).lower() for m in PUBLIC.finditer(
                " | ".join((ta, tb, r.get("where", ""))))}))
        else:
            r["shared_authors"], r["n_shared_authors"], r["n_authors_a"], r["n_authors_b"] = "", "", "", ""
            r["cites"], r["public_hint"] = "", ""
        r["retracted_a"], r["retracted_b"] = retracted(r["paper_a"]), retracted(r["paper_b"])
    cols = list(rows[0].keys())
    with open(d / "pairs_classified.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    import collections
    print(collections.Counter(r["label"] for r in rows))
    diff = [r for r in rows if r["label"] == "different"]
    print("different, shared authors:", sum(1 for r in diff if r["n_shared_authors"] > 0),
          "no shared authors:", sum(1 for r in diff if r["n_shared_authors"] == 0 and r["n_authors_a"] and r["n_authors_b"]),
          "authors unknown:", sum(1 for r in diff if not (r["n_authors_a"] and r["n_authors_b"])))
    left = [r for r in diff if r["n_shared_authors"] == 0 and not r["cites"] and not r["public_hint"]]
    print("different:", len(diff), " one cites the other:", sum(1 for r in diff if r["cites"]),
          " public-source words:", sum(1 for r in diff if r["public_hint"]),
          " no shared author, no citation, no public-source words:", len(left))


if __name__ == "__main__":
    main()
