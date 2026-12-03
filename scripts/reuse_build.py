"""Build one paper folder per data-reuse pair (after scripts/reuse_rank.py), ready for triage.

usage: python scripts/reuse_build.py SCAN_DIR PROJECT [--top N | --only PMCID_LATER ...] [--skip-hubs]

The folder is the LATER paper's (the one that would have copied), made the toolkit's way
(workbench.write_paper_folder: <slug>/<slug>.xml from the mirrored JATS, metadata.json), with:
  <slug>.pdf                      the later paper's PDF (PMC OA bucket, MD5-checked)
  reuse_source/<pmcid>.pdf|.xml   the earlier paper, and source_metadata.json (its PMC record)
  reuse_evidence.json             every shared sequence: both papers' page, kind, axis, box, n, values
  reuse_context_<PMCID>.md        per earlier paper; reuse_context.md joins them. What the triage agent reads first (pair facts, both papers' methods
                                  and data statements, captions, the shared sequences, picture list)
  reuse_crop_<PMCID>_<k>.png      earlier page region | later page region, shared values boxed in red
A pair whose later paper already has a folder adds its evidence there (one folder, several sources).
Read-only on the mirror; downloads only the two PDFs per pair.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/AA_forensic_metascience/forensic-metascience-ai-toolkit/src")
import reuse_classify as rc  # noqa: E402
from triage_extract import text, sec_title  # noqa: E402

MAX_CROPS = 6


def article_facts(xml: Path) -> dict:
    out = {"affiliations": [], "authors": [], "abstract": "", "methods": "", "availability": [],
           "table_captions": [], "figure_captions": [], "funding": ""}
    try:
        root = ET.parse(xml).getroot()
    except Exception:  # noqa: BLE001
        return out
    for c in root.iter("contrib"):
        if c.get("contrib-type", "author") == "author":
            n = " ".join(x for x in (text(c.find(".//given-names")), text(c.find(".//surname"))) if x)
            if n:
                out["authors"].append(n)
    out["affiliations"] = [text(a)[:200] for a in root.iter("aff")][:8]
    out["abstract"] = text(root.find(".//abstract"))[:1500]
    for sec in root.iter("sec"):
        t = sec_title(sec).lower()
        st = (sec.get("sec-type") or "").lower()
        if ("method" in t or "material" in t or "method" in st or "participants" in t or "study design" in t) \
                and not out["methods"]:
            out["methods"] = text(sec)[:2500]
        if "availab" in t or "availab" in st:
            out["availability"].append(text(sec)[:700])
    for n in list(root.iter("notes")) + list(root.iter("custom-meta")) + list(root.iter("fn")):
        t = text(n)
        if "availab" in t.lower()[:200]:
            out["availability"].append(t[:700])
    out["availability"] = list(dict.fromkeys(out["availability"]))[:2]
    out["table_captions"] = [f"{text(tw.find('label'))} {text(tw.find('caption'))[:300]}" for tw in root.iter("table-wrap")][:20]
    out["figure_captions"] = [f"{text(f.find('label'))} {text(f.find('caption'))[:300]}" for f in root.iter("fig")][:20]
    fs = [text(f)[:300] for f in root.iter("funding-group")]
    out["funding"] = fs[0] if fs else ""
    return out


def fetch_pdf(pmcid_v: str, dest: Path) -> str:
    from rngdetect.corpus import pmc_pdfs
    if dest.exists():
        return "present"
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        rec = pmc_pdfs.fetch(pmcid_v, Path(td), mirror=pmc_pdfs.MIRROR)
        if rec.get("status") == "fetched":
            Path(rec["path"]).replace(dest)
        return rec.get("status", "?")


def evidence_rows(scan: Path, a: str, b: str) -> list[dict]:
    """Every shared sequence of the pair, with box and full values read back from the value store."""
    import pyarrow.parquet as pq
    out, seen = [], set()
    for line in open(scan / "groups.jsonl"):
        g = json.loads(line)
        rows = [r for r in g["rows"] if r["pmcid"] in (a, b)]
        if {r["pmcid"] for r in rows} != {a, b}:
            continue
        side = {}
        for r in rows:
            if r["pmcid"] in side:
                continue
            t = pq.read_table(r["f"], columns=["locator", "kind", "axis", "bbox", "n", "values", "family"]) \
                .slice(r["r"], 1).to_pylist()[0]
            side[r["pmcid"]] = {"page": int(re.sub(r"\D", "", t["locator"]) or 0), "kind": t["kind"],
                                "axis": t["axis"], "bbox": t["bbox"], "n": t["n"], "family": t["family"],
                                "values": [round(v, 6) if v is not None else None for v in t["values"]]}
        key = (side[a]["page"], side[a]["family"], side[a]["axis"], side[b]["page"], side[b]["family"], side[b]["axis"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"keytype": g["keytype"], "earlier_or_a": side[a], "later_or_b": side[b]})
    return out


def crops(paper_dir: Path, pdf_a: Path, pdf_b: Path, ev: list[dict], tag: str) -> list[str]:
    import fitz
    by_pages = collections.defaultdict(list)
    for e in ev:
        by_pages[(e["earlier_or_a"]["page"], e["later_or_b"]["page"])].append(e)
    names = []
    da, db = fitz.open(str(pdf_a)), fitz.open(str(pdf_b))
    for k, ((pa, pb), es) in enumerate(sorted(by_pages.items(), key=lambda kv: -len(kv[1]))[:MAX_CROPS], 1):
        imgs = []
        for doc, page_no, side in ((da, pa, "earlier_or_a"), (db, pb, "later_or_b")):
            if not 1 <= page_no <= len(doc):
                continue
            page = doc[page_no - 1]
            boxes = [fitz.Rect(e[side]["bbox"]) for e in es if e[side].get("bbox")]
            for r in boxes:
                page.draw_rect(r, color=(1, 0, 0), width=1.0)
            if boxes:
                u = boxes[0]
                for r in boxes[1:]:
                    u |= r
                clip = fitz.Rect(page.rect.x0, u.y0 - 80, page.rect.x1, u.y1 + 80) & page.rect
            else:
                clip = page.rect
            imgs.append(page.get_pixmap(dpi=110, clip=clip))
        if len(imgs) != 2:
            continue
        w = imgs[0].width + imgs[1].width + 20
        h = max(imgs[0].height, imgs[1].height)
        out = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, w, h), False)
        out.set_rect(out.irect, (255, 255, 255))
        imgs[0].set_origin(0, 0)
        imgs[1].set_origin(imgs[0].width + 20, 0)
        for im in imgs:
            if im.alpha:
                im = fitz.Pixmap(im, 0)
            out.copy(im, im.irect)
        name = f"reuse_crop_{tag}_{k}.png"
        out.save(str(paper_dir / name))
        names.append(f"`{name}`: earlier page {pa} (left) | later page {pb} (right), {len(es)} shared sequence(s)")
    return names


def fmt_vals(v: list, n: int = 12) -> str:
    return ", ".join("NA" if x is None else f"{x:g}" for x in v[:n]) + (" ..." if len(v) > n else "")


def build(scan: Path, project: Path, cand: dict) -> Path:
    from rngdetect.report.workbench import write_paper_folder
    early, late = cand["earlier"], cand["later"]
    xml_late = rc._dir(late) / f"{late}.xml"
    paper_dir, facts = write_paper_folder(project, late.split(".")[0], xml_late.read_bytes(), shard="reuse_scan",
                                          source="PMC OA mirror (data-reuse scan)")
    slug = paper_dir.name
    src = paper_dir / "reuse_source"
    src.mkdir(exist_ok=True)
    st_late = fetch_pdf(late, paper_dir / f"{slug}.pdf")
    st_early = fetch_pdf(early, src / f"{early}.pdf")
    (src / f"{early}.xml").write_bytes((rc._dir(early) / f"{early}.xml").read_bytes())
    (src / f"{early}.source_metadata.json").write_text(json.dumps(rc.record(early), indent=1))
    ev = evidence_rows(scan, cand["paper_a"], cand["paper_b"])
    a_is_early = cand["paper_a"] == early
    for e in ev:                                   # name the sides by date, not by PMCID order
        if not a_is_early:
            e["earlier_or_a"], e["later_or_b"] = e["later_or_b"], e["earlier_or_a"]
        e["earlier"], e["later"] = e.pop("earlier_or_a"), e.pop("later_or_b")
    evf = paper_dir / "reuse_evidence.json"
    allev = json.loads(evf.read_text()) if evf.exists() else {"sources": {}}
    allev["later"] = late
    allev["sources"][early] = {"pair": cand, "pdf_status": {"later": st_late, "earlier": st_early}, "shared": ev}
    evf.write_text(json.dumps(allev, indent=1))
    pics = []
    if (paper_dir / f"{slug}.pdf").exists() and (src / f"{early}.pdf").exists():
        tmp = [{"earlier_or_a": e["earlier"], "later_or_b": e["later"]} for e in ev]
        pics = crops(paper_dir, src / f"{early}.pdf", paper_dir / f"{slug}.pdf", tmp, early.split(".")[0])
    fe, fl = article_facts(src / f"{early}.xml"), article_facts(xml_late)
    md = [f"# Data-reuse context: {slug}", "",
          "An automated scan found numbers that are identical (up to scale and offset) in two papers by",
          "different authors. The LATER paper is this folder's paper; the EARLIER one is in `reuse_source/`.", "",
          "## The pair", "",
          f"- **Earlier:** {early}, {cand['title_earlier']} ({rc.record(early).get('citation', '')})",
          f"- **Later (this folder):** {late}, {cand['title_later']} ({rc.record(late).get('citation', '')})",
          f"- shared sequences: {cand['shared_sequences']} ({cand['table_seqs']} from tables, "
          f"{cand['figure_seqs']} from plotted figure data); longest {cand['max_n']} values",
          f"- later paper cites the earlier one (DOI/PMID/PMCID in its reference list): {cand['cites']}",
          f"- same journal: {cand['same_journal']}; either paper's number of partners in the whole scan: {cand['hub_degree']}",
          f"- PDFs: later `{slug}.pdf` ({st_late}); earlier `reuse_source/{early}.pdf` ({st_early})", ""]
    for name, f in (("Earlier", fe), ("Later", fl)):
        md += [f"## {name} paper", "",
               f"- authors: {', '.join(f['authors'][:15])}",
               f"- affiliations: {' | '.join(f['affiliations'][:4])}",
               f"- funding: {f['funding'][:300]}", "",
               f"**Abstract:** {f['abstract']}", "",
               f"**Methods (start):** {f['methods'] or '(none found)'}", "",
               f"**Data availability:** {' | '.join(f['availability']) or '(none found)'}", "",
               "**Table captions:**", ""] + [f"- {c}" for c in f["table_captions"]] + [""] + \
              ["**Figure captions:**", ""] + [f"- {c}" for c in f["figure_captions"][:12]] + [""]
    md += ["## Shared sequences (earlier | later)", "",
           "Values are as extracted: table cells, or for figures the marker positions in PDF points",
           "(scale and offset differ between the two copies; the order and spacing are what match).", ""]
    for i, e in enumerate(ev[:40], 1):
        E, L = e["earlier"], e["later"]
        md.append(f"{i}. earlier p{E['page']} {E['kind']} {E['axis']} n={E['n']}: {fmt_vals(E['values'])}")
        md.append(f"   later   p{L['page']} {L['kind']} {L['axis']} n={L['n']}: {fmt_vals(L['values'])}")
    if len(ev) > 40:
        md.append(f"... {len(ev) - 40} more in reuse_evidence.json")
    md += ["", "## Pictures", ""] + ([f"- {p}" for p in pics] or ["(none: a PDF is missing)"]) + [""]
    # one context per source; reuse_context.md joins them (a later paper can have several sources)
    (paper_dir / f"reuse_context_{early.split('.')[0]}.md").write_text("\n".join(md))
    parts = sorted(paper_dir.glob("reuse_context_PMC*.md"))
    head = ([f"This paper shares data with {len(parts)} earlier papers; each section below is one pair.", ""]
            if len(parts) > 1 else [])
    (paper_dir / "reuse_context.md").write_text("\n".join(head) + "\n\n".join(p.read_text() for p in parts))
    return paper_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("project", type=Path)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cands = list(csv.DictReader(open(a.scan / "candidates.csv")))
    if a.only:
        cands = [c for c in cands if c["later"] in a.only or c["earlier"] in a.only]
    else:
        cands = cands[:a.top]
    a.project.mkdir(parents=True, exist_ok=True)
    for c in cands:
        try:
            d = build(a.scan, a.project, c)
            print(f"{c['later']} <- {c['earlier']}: {d.name}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{c['later']} <- {c['earlier']}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
