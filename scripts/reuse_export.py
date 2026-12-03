"""Export triaged data-reuse folders (scripts/reuse_build.py + run_reuse_agents.py) to the webapp.

usage: python scripts/reuse_export.py PROJECT [--push] [--no-group] [--dry-run]

For every paper folder with reuse_evidence.json, writes <folder>/forensic_review_reuse/findings.v2.json
and run_meta.json: one finding per earlier paper the numbers also appear in, producer `reuse_track`,
anchored by page and box on this paper's PDF, with the shared values side by side and the agent's
triage (reuse_triage.md) in the notes. Every row is quarantined (a new detector; a match is not a
finding of misconduct). Provisional severity: C 3, B 2, A 1.

Grouping (unless --no-group), as the RNG project: `Screen artefact: yes` -> screen_artefacts/,
other A not worth reporting -> likely_innocent/; B, C and A worth reporting stay at the top level.
--push sends the runs to the LOCAL findings database under corpus PROJECT's name (the webapp syncs from
it); db_push refuses any non-local host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).parent))
from run_reuse_agents import check_note  # noqa: E402

PRODUCER = CHANNEL = "reuse_track"
RUN_DIR = "forensic_review_reuse"
SEVERITY = {"C": 3, "B": 2, "A": 1}
SAMPLE = 20
QUARANTINE_REASON = ("rngdetect data-reuse scan: a new deterministic detector. A match shows that these "
                     "numbers also appear, up to scale and offset, in another paper with no shared author; "
                     "it does not by itself show copying (quoting, shared public data and production errors "
                     "are common). The triage note gives an AI agent's first reading.")


def triage_sections(note: str) -> dict:
    out, cur = {}, None
    for line in note.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def xml_authors(xml: Path) -> list[str]:
    """Author names in order, Vancouver style ("Jami SA"), from a JATS article's front matter."""
    import xml.etree.ElementTree as ET
    out = []
    try:
        for _, el in ET.iterparse(xml, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "contrib" and el.get("contrib-type", "author") == "author":
                sn, gn = el.find(".//surname"), el.find(".//given-names")
                if sn is not None and sn.text:
                    ini = "".join(w[0] for w in re.split(r"[\s.-]+", gn.text or "") if w) if gn is not None else ""
                    out.append(f"{sn.text.strip()} {ini}".strip())
                else:
                    coll = el.find(".//collab")
                    if coll is not None and coll.text:
                        out.append(coll.text.strip())
            elif tag in ("body", "back"):
                break
    except (OSError, ET.ParseError):
        pass
    return out


def union_box(boxes: list) -> list | None:
    bs = [b for b in boxes if b]
    if not bs:
        return None
    return [min(b[0] for b in bs) - 3, min(b[1] for b in bs) - 3, max(b[2] for b in bs) + 3, max(b[3] for b in bs) + 3]


def build_doc(d: Path) -> tuple[dict, dict]:
    from rngdetect.report import workbench as wb
    findings_v2, _ = wb._toolkit()
    from rngdetect import __version__
    from rngdetect.provenance import code_sha256
    code = code_sha256()[:16]
    ev = json.loads((d / "reuse_evidence.json").read_text())
    ok, fields = check_note(d / "reuse_triage.md")
    note = (d / "reuse_triage.md").read_text() if (d / "reuse_triage.md").exists() else ""
    sec = triage_sections(note)
    cat = fields.get("Category", "B")
    pdf = f"{d.name}.pdf"
    rows = []
    for early, src in sorted(ev["sources"].items()):
        pair, shared = src["pair"], src["shared"]
        rec = json.loads(next((d / "reuse_source").glob(f"{early}.source_metadata.json")).read_text()) \
            if list((d / "reuse_source").glob(f"{early}.source_metadata.json")) else {}
        by_page: dict[int, list] = {}
        for s in shared:
            by_page.setdefault(s["later"]["page"], []).append(s["later"].get("bbox"))
        anchors = []
        for page, boxes in sorted(by_page.items(), key=lambda kv: -len(kv[1])):
            box = union_box(boxes)
            anchors.append({"kind": "page_bbox", "file": pdf, "page": page, **({"bbox": [round(v, 2) for v in box]} if box else {})})
        n_tab = sum(1 for s in shared if s["later"]["kind"] == "pdf_table")
        pages = sorted(by_page)
        where = f"page{'s' if len(pages) > 1 else ''} {', '.join(map(str, pages[:6]))}"
        what = "table values" if n_tab else "plotted values"
        title = (f"{where}: {len(shared)} sequences of {what} also in {pair['title_earlier'][:80]} "
                 f"({early.split('.')[0]})")
        desc = (f"{len(shared)} sequences (longest {pair['max_n']} values) on {where} of this paper are identical, "
                f"up to scale and offset, to values in an earlier paper with no author in common: "
                f"{pair['title_earlier']} ({rec.get('citation', early)}). Triage: category {cat}, "
                f"{fields.get('Explanation', 'untriaged')}. " + (sec.get("Reasoning", "")[:350]))
        seqs = [{"earlier_page": s["earlier"]["page"], "later_page": s["later"]["page"], "kind": s["later"]["kind"],
                 "axis": s["later"]["axis"], "n": s["later"]["n"],
                 "earlier_bbox": s["earlier"].get("bbox"), "later_bbox": s["later"].get("bbox"),
                 "earlier_values": s["earlier"]["values"][:SAMPLE], "later_values": s["later"]["values"][:SAMPLE]}
                for s in shared[:40]]
        # Every shared sequence's box on the earlier PDF (not only the 40 listed), for the second pane.
        source_boxes = [{"page": s["earlier"]["page"], "bbox": [round(v, 2) for v in s["earlier"]["bbox"]]}
                        for s in shared if s["earlier"].get("bbox")]
        rows.append({
            "slug": f"reuse_{early.split('.')[0].lower()}",
            "producer": PRODUCER, "technique": "no_tool_exists", "computed_by": "deterministic_track",
            "title": title, "description": desc, "location": where,
            "outcome": "problem", "provisional_severity": SEVERITY.get(cat, 2), "severity_is_provisional": True,
            "impossible": False, "quarantined": True, "quarantine_reason": QUARANTINE_REASON,
            "inputs": {"file": pdf, "source_pmcid": early,
                       # Paper-relative path of the earlier paper's PDF: the webapp opens it in a
                       # second pane beside this paper's PDF, with the shared values boxed.
                       "source_pdf": (f"reuse_source/{early}.pdf" if (d / "reuse_source" / f"{early}.pdf").is_file()
                                      else None), "source_doi": rec.get("doi") or pair["doi_earlier"],
                       "source_title": pair["title_earlier"],
                       "source_authors": xml_authors(d / "reuse_source" / f"{early}.xml"),
                       "paper_pmcid": (pair.get("later") or "").split(".")[0] or None,
                       "paper_authors": xml_authors(d / f"{d.name}.xml"), "source_citation": rec.get("citation", ""),
                       "n_shared": len(shared), "max_n": int(pair["max_n"]), "cites": pair["cites"] == "True",
                       "triage_category": cat, "triage_explanation": fields.get("Explanation"),
                       "triage_direction": fields.get("Direction"), "triage_confidence": fields.get("Confidence"),
                       "worth_reporting": fields.get("Worth reporting")},
            "reported": {"later_first_values": seqs[0]["later_values"] if seqs else []},
            "computed": {"sequences": seqs, "source_boxes": source_boxes, "n_sequences_not_listed": max(0, len(shared) - 40)},
            "anchors": anchors,
            "notes": (f"Triage ({re.search(r'Triaged by: (.*)', note)[1] if 'Triaged by:' in note else 'none'}): "
                      + " ".join(sec.get("What each paper says the numbers are", "").split())[:900]
                      + " | To check: " + " ".join(sec.get("For a person to check", "").split())[:500]
                      + f" | Scan: rngdetect {__version__} (code {code}), scripts/reuse_scan.py over the PDF "
                        "screen's value store; side-by-side crops reuse_crop_*.png in the paper folder."),
            "reproduction_kind": "no_command_applies",
        })
    for r in rows:
        r["title"] = findings_v2.clip(r["title"], findings_v2.TITLE_MAX)
        r["description"] = findings_v2.clip(r["description"], 700)
    findings_v2.assign_finding_ids(rows, d.name)
    findings_v2.clamp_provisionals(rows)
    for r in rows:
        r["severity"] = r["provisional_severity"]
    meta = {}
    try:
        meta = json.loads((d / "metadata.json").read_text())
    except (OSError, ValueError):
        pass
    analysed = datetime.fromtimestamp((d / "reuse_evidence.json").stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    ident = json.dumps({"paper": d.name, "code": code, "sources": sorted(ev["sources"]), "note": hashlib.sha256(note.encode()).hexdigest()}, sort_keys=True)
    doc = {"schema_version": "2.0", "paper_id": d.name, "run_id": "r_reuse_" + hashlib.sha256(ident.encode()).hexdigest()[:16],
           "paper_metadata": findings_v2.paper_metadata_projection(meta), "findings": rows,
           "channels": findings_v2.channels_block(**{CHANNEL: ("ran", f"rngdetect data-reuse scan: {len(rows)} earlier "
                                                               f"paper(s) share numbers with this one; triage {cat}")}),
           "adjudication": {"ran": False},
           "provenance": {"pipeline_version": f"rngdetect {__version__} (code {code})", "analysed_at": analysed,
                          "analysed_at_source": "recorded", "backend": "rngdetect"}}
    if meta.get("title"):
        doc["paper_title"] = meta["title"]
    run_meta = {"component": PRODUCER, "kind": PRODUCER, "analysed_at": analysed, "analysed_at_source": "recorded",
                "rngdetect_version": __version__, "code_sha256": code, "n_findings": len(rows),
                "triage": fields, "sources": sorted(ev["sources"])}
    return doc, run_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--no-group", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from rngdetect.report import workbench as wb
    folders = [p.parent for p in a.project.glob("*/reuse_evidence.json")] + \
              [p.parent for p in a.project.glob("*/*/reuse_evidence.json")]
    docs, counts = [], {}
    for d in sorted(folders):
        if not (d / "reuse_triage.md").exists():
            continue
        doc, meta = build_doc(d)
        wb.validate_document(doc)
        _, f = check_note(d / "reuse_triage.md")
        group = None
        if not a.no_group:
            if f.get("Screen artefact") == "yes":
                group = "screen_artefacts"
            elif f.get("Category") == "A" and f.get("Worth reporting") != "yes":
                group = "likely_innocent"
        counts[group or "top"] = counts.get(group or "top", 0) + 1
        if a.dry_run:
            continue
        if group and d.parent.name != group:
            (a.project / group).mkdir(exist_ok=True)
            d = Path(shutil.move(str(d), str(a.project / group / d.name)))
        out = d / RUN_DIR
        out.mkdir(exist_ok=True)
        wb._write_json(out / "findings.v2.json", doc)
        wb._write_json(out / "run_meta.json", meta)
        docs.append((d, doc, meta))
    print(f"{len(docs) or sum(counts.values())} folder(s): {counts}")
    if a.push and docs:
        from forensic_metascience_ai_toolkit import db_push
        conn = db_push._connect(None)          # refuses any non-local host
        try:
            for d, doc, meta in docs:
                db_push.push_run(conn, doc, meta, d, a.project.name, run_name=RUN_DIR)
                conn.commit()
        finally:
            conn.close()
        print(f"pushed {len(docs)} runs to corpus {a.project.name}")


if __name__ == "__main__":
    main()
