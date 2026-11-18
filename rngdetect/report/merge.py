"""Merge PDF-screen findings into a paper folder that another project already holds.

The PDF screen (`rngdetect pmc-pdfs`) exports into its own project, rng_europepmc_screen_pdfs. When the
article already has a folder in the main project (rng_europepmc_screen: table, spreadsheet or archive
hits), a second folder would make a second review and a second repo for the same paper. Instead:

1. `novel_hits`: PDF hits whose matched draws repeat a block of the folder's existing findings (same
   generator and seed, overlapping stream positions) are dropped: the PDF often prints the very table
   the XML screen already matched.
2. If any remain, they are exported into a scratch project (the normal PDF export) and `splice` adds
   those findings to the existing folder's `forensic_review_rng/findings.v2.json`, the replay kit under
   `forensic_review_rng/replay/pdf/`, the PDF if the folder lacks it, and pushes the run to the local
   database under the folder's own project. The folder's other findings are not touched.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

RUN_DIR = "forensic_review_rng"


def _computed(f: dict) -> dict:
    c = f.get("computed") or {}
    return json.loads(c) if isinstance(c, str) else c


def finding_blocks(paper_dir: Path) -> list[tuple[str, int, int, int]]:
    """(generator, seed, offset, n) of every matched block the folder's findings list."""
    p = Path(paper_dir) / RUN_DIR / "findings.v2.json"
    if not p.exists():
        return []
    out = []
    for f in json.loads(p.read_text()).get("findings", []):
        c = _computed(f)
        for b in c.get("blocks") or []:
            if "offset" in b and "n" in b:
                out.append((b["generator"], int(b["seed"]), int(b["offset"]), int(b["n"])))
        inp = f.get("inputs") or {}
        if c.get("n_blocks_not_listed") and inp.get("generator") is not None:
            # unlisted blocks: count the whole generator/seed as covered rather than export a duplicate
            out.append((inp["generator"], int(inp["seed"]), 0, 1 << 40))
    return out


def overlaps(h: dict, blocks) -> bool:
    lo, hi = int(h["offset"]), int(h["offset"]) + int(h.get("n") or 1)
    return any(g == h["generator"] and s == int(h["seed"]) and o < hi and lo < o + n for g, s, o, n in blocks)


def novel_hits(hits: list[dict], blocks) -> list[dict]:
    """The hits that would make findings (tier 1-2, not plot jitter) and repeat none of `blocks`."""
    return [h for h in hits if h["tier"] <= 2 and h.get("role_hint") != "jitter" and not overlaps(h, blocks)]


def folders_by_pmcid(project: Path) -> dict[str, Path]:
    """PMCID (no version) -> paper folder, top level or one group down (likely_innocent/, ...)."""
    out: dict[str, Path] = {}
    project = Path(project)
    for prov in list(project.glob("*/*.provenance.json")) + list(project.glob("*/*/*.provenance.json")):
        d = prov.parent
        if d.name != prov.name[: -len(".provenance.json")] or d.is_symlink():
            continue
        try:
            pmcid = json.loads(prov.read_text()).get("pmcid")
        except (OSError, ValueError):
            continue
        if pmcid:
            out.setdefault(pmcid.split(".")[0].upper(), d)
    return out


def _md5(p: Path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def splice(target: Path, scratch: Path, *, corpus: str, push: bool = True, log=print) -> dict:
    """Add the findings of the scratch folder's run (a PDF-only export of the same article) to
    `target`'s run, with the PDF and replay kit, then push `target`'s run under `corpus`."""
    target, scratch = Path(target), Path(scratch)
    tdoc_p, sdoc_p = target / RUN_DIR / "findings.v2.json", scratch / RUN_DIR / "findings.v2.json"
    tdoc, sdoc = json.loads(tdoc_p.read_text()), json.loads(sdoc_p.read_text())
    have = {f.get("finding_id") for f in tdoc["findings"]}
    new = [f for f in sdoc["findings"] if f.get("finding_id") not in have]
    if not new:
        return {"added": 0}

    # the screened PDF: reuse the folder's copy if it is the same file, else keep both
    pdf_name = None
    for sp in scratch.glob("*.pdf"):
        tp = target / f"{target.name}.pdf"
        if not tp.exists():
            shutil.copy2(sp, tp)
            src = scratch / f"{scratch.name}.pdf_source.json"
            if src.exists():
                shutil.copy2(src, target / f"{target.name}.pdf_source.json")
            pdf_name = tp.name
        elif _md5(tp) == _md5(sp):
            pdf_name = tp.name
        else:
            alt = target / f"{target.name}.pmc_oa.pdf"
            shutil.copy2(sp, alt)
            pdf_name = alt.name
        break
    for f in new:
        if pdf_name:
            for a in f.get("anchors") or []:
                if a.get("file", "").endswith(".pdf"):
                    a["file"] = pdf_name
            if str((f.get("inputs") or {}).get("file", "")).endswith(".pdf"):
                f["inputs"]["file"] = pdf_name
        c = _computed(f)
        if c.get("replay_kit"):
            c["replay_kit"]["dir"] = f"{RUN_DIR}/replay/pdf"
            f["computed"] = c
        f["notes"] = (f.get("notes") or "") + " Added from the PMC PDF screen (rngdetect pmc-pdfs)."

    skit = scratch / RUN_DIR / "replay"
    if skit.is_dir():
        dst = target / RUN_DIR / "replay" / "pdf"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(skit, dst)
    for extra in scratch.joinpath(RUN_DIR).glob("triage_*"):
        shutil.copy2(extra, target / RUN_DIR / f"pdf_{extra.name}")

    tdoc["findings"] += new
    ch = tdoc.setdefault("channels", {}).setdefault("rng_track", {"state": "ran", "detail": ""})
    sdet = (sdoc.get("channels") or {}).get("rng_track", {}).get("detail", "")
    ch["detail"] = (ch.get("detail") or "") + f" PMC PDF screen (merged {datetime.now(timezone.utc):%Y-%m-%d}): {sdet}"
    tmp = tdoc_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(tdoc, indent=1, ensure_ascii=False))
    tmp.replace(tdoc_p)
    log(f"  merged {len(new)} PDF finding(s) into {target}")

    pushed = None
    if push:
        from .workbench import push_docs
        meta = json.loads((target / RUN_DIR / "run_meta.json").read_text())
        pushed = push_docs([(target, tdoc, meta)], corpus=corpus, log=lambda *a: None)
    return {"added": len(new), "pushed": pushed, "pdf": pdf_name}
