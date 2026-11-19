"""Measure the plot-jitter rules against papers a triage agent has already labelled.

usage:
  python scripts/jitter_eval.py build [--jobs 4]     # parse each paper's PDF once, cache its marker families
  python scripts/jitter_eval.py score [--show]       # re-run sequences_from_family on the cache, score it

`build` reads every paper folder of the PDF project that has an rng_triage.md and RNG findings,
and stores, per paper, the triage label and, per vector-PDF marker family, the arguments
`sequences_from_family` received (the family, calibrations, numeric-tick flags) plus the words
around the family's frame. `score` runs the CURRENT rngdetect.sources.common on that cache, so a
rule change is measured in seconds, without parsing PDFs again.

Labels (from the triage note, see prompts/triage_agent.md):
  jitter    Screen artefact: yes (plot jitter)                   -> every matched sequence should be jitter
  keep      Category B or C (the paper's top level)              -> no matched sequence may become jitter
  other     Category A, or another artefact                      -> reported, not scored
A paper counts as caught when every sequence that carried a finding is now jitter (so its findings
would drop to tier 3 and it would not be exported), and as lost when any is.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
PROJECT = Path("/home/dan/Dropbox/AAA_METASCIENCE_OBSERVATORY/forensic_metascience_papers/rng_europepmc_screen_pdfs")
CACHE = HERE / "runs" / "jitter_eval"


def label(folder: Path) -> str | None:
    t = folder / "rng_triage.md"
    if not t.exists():
        return None
    text = t.read_text(errors="replace")
    art = re.search(r"Screen artefact:\**\s*(.{0,80})", text)
    if art and "plot jitter" in art.group(1).lower() and art.group(1).lower().lstrip(" *").startswith("yes"):
        return "jitter"
    cat = re.search(r"^Category:\s*([ABC])", text, re.M)
    if cat and cat.group(1) in "BC" and folder.parent == PROJECT:
        return "keep"
    return "other"


def targets(folder: Path) -> list[dict]:
    """The sequences that carried a finding: page family, axis, scope, with the block's tier."""
    f = folder / "forensic_review_rng" / "findings.v2.json"
    if not f.exists():
        return []
    out = {}
    for x in json.loads(f.read_text())["findings"]:
        if x.get("producer") != "rng_track":
            continue
        for b in (x.get("computed") or {}).get("blocks", []):
            k = (b["family"], b["axis"], b["scope"])
            out.setdefault(k, {"family": b["family"], "axis": b["axis"], "scope": b["scope"],
                               "tier": b.get("tier"), "n": 0, "page": (x.get("inputs") or {}).get("page")})
            out[k]["n"] += b.get("n", 0)
    return list(out.values())


def build_one(folder: Path) -> str:
    import numpy as np  # noqa: F401
    from rngdetect.sources import pdf_vector
    dest = CACHE / f"{folder.name}.pkl"
    if dest.exists():
        return f"{folder.name}\tcached"
    pdfs = sorted(p for p in folder.glob("*.pdf"))
    tg = targets(folder)
    if not pdfs or not tg:
        return f"{folder.name}\tskip (no pdf or no findings)"
    pages = {int(re.match(r"p(\d+)", t["family"]).group(1)) for t in tg}
    rec = []
    orig = pdf_vector.sequences_from_family

    def spy(fam, kind, file, locator, name, precision, ordered, cx=None, cy=None, nx=None, ny=None):
        rec.append({"fam": fam, "name": name, "locator": locator, "precision": precision, "ordered": ordered,
                    "cx": cx, "cy": cy, "nx": nx, "ny": ny})
        return []

    pdf_vector.sequences_from_family = spy
    try:
        import fitz
        doc = fitz.open(str(pdfs[0]))
        # parse only the pages that carried findings (the rest cannot change the score)
        for pno in sorted(pages):
            if pno - 1 >= len(doc):
                continue
            page = doc[pno - 1]
            fams = pdf_vector.families_on_page(page)
            words = page.get_text("words") if fams else []
            for k, fam in enumerate(fams):
                frame = fam.panel or fam.bbox
                n0 = len(rec)
                spy(fam, "pdf_vector", str(pdfs[0]), f"page {pno}", f"p{pno}-fam{k}", pdf_vector.PRECISION_PT, True,
                    pdf_vector.calibrate(words, frame, "x"), pdf_vector.calibrate(words, frame, "y"),
                    pdf_vector.is_numeric_axis(words, frame, "x"), pdf_vector.is_numeric_axis(words, frame, "y"))
                x0, y0, x1, y1 = frame
                rec[n0]["words"] = [tuple(w[:5]) for w in words
                                    if x0 - 60 <= w[0] <= x1 + 60 and y0 - 40 <= w[1] <= y1 + 40]
    except Exception as e:  # noqa: BLE001
        return f"{folder.name}\terror {type(e).__name__}: {str(e)[:100]}"
    finally:
        pdf_vector.sequences_from_family = orig
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as fh:
        pickle.dump({"paper": folder.name, "group": folder.parent.name if folder.parent != PROJECT else "top",
                     "label": label(folder), "targets": tg, "families": rec}, fh)
    return f"{folder.name}\t{len(rec)} families on {len(pages)} pages"


def build(a) -> None:
    folders = [d for d in sorted(PROJECT.glob("10.*")) + sorted(PROJECT.glob("*/10.*"))
               if d.is_dir() and label(d)]
    print(f"{len(folders)} labelled papers", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for fut in as_completed([ex.submit(build_one, d) for d in folders]):
            print(fut.result(), flush=True)


def score(a) -> None:
    """Every finding block is replayed through the current rules: the sequence's role from
    extraction (sources/common.py), then the post-match block test and the both-axes restore
    (match/jitter.py), as hit_from_block and verify_shard apply them."""
    import numpy as np
    from rngdetect.match.jitter import block_is_jitter, settle_jitter_blocks
    from rngdetect.sources.common import sequences_from_family
    tally = Counter()
    rows = []
    for p in sorted(CACHE.glob("*.pkl")):
        c = pickle.loads(p.read_bytes())
        seqs = {}
        for f in c["families"]:
            for s in sequences_from_family(f["fam"], "pdf_vector", "x.pdf", f["locator"], f["name"], f["precision"],
                                           f["ordered"], f["cx"], f["cy"], f["nx"], f["ny"]):
                seqs[(s.provenance.family, s.provenance.axis, s.provenance.scope)] = s
        hits = []
        for b in _blocks(c):
            k = (b["family"], b["axis"], b["scope"])
            if "-fam" not in b["family"]:
                continue
            s = seqs.get(k)
            fam_seq = seqs.get((b["family"], b["axis"], "family"))
            # a cluster of a family that is one jitter strip is no longer extracted (sources/common.py)
            role = s.role_hint if s is not None else "jitter" if fam_seq is not None and fam_seq.role_hint == "jitter" \
                else "missing"
            extra = {}
            if s is not None and role != "jitter":
                other = s.provenance.extra.get("other_axis")
                lo, hi = b["obs_start"], b["obs_end"]
                if other is not None and len(other) >= hi and hi <= len(s.values) and \
                        block_is_jitter(b["generator"], s.values[lo:hi], np.asarray(other)[lo:hi]):
                    extra["jitter_block"] = {"tier": b.get("tier"), "role": role}
                    role = "jitter"
            hits.append({"file": "x", "locator": "", "family": b["family"], "seed": b["seed"], "axis": b["axis"],
                         "generator": b["generator"],
                         "scope": b["scope"], "role_hint": role, "tier": 3 if role == "jitter" else b.get("tier"),
                         "extra": extra})
        settle_jitter_blocks(hits)
        if not hits:
            tally[(c["label"], "no figure finding")] += 1
            continue
        got = [h["role_hint"] for h in hits]
        jit = sum(r == "jitter" for r in got)
        state = "caught" if jit == len(got) else "partly" if jit else "missed"
        if "missing" in got and not jit:
            state = "missing"
        tally[(c["label"], state)] += 1
        rows.append((c["label"], state, c["paper"], c["group"],
                     sorted({(h["family"], h["axis"], h["scope"], h["role_hint"]) for h in hits})))
    for lab in ("jitter", "keep", "other"):
        print(f"{lab:7s}", {s: tally[(lab, s)] for s in ("caught", "partly", "missed", "missing", "no figure finding")
                            if tally[(lab, s)]})
    if a.show:
        for r in rows:
            if (r[0] == "jitter" and r[1] != "caught") or (r[0] == "keep" and r[1] != "missed") or a.show == "all":
                print(*r[:4], r[4][:4], sep="\t")


def _blocks(c: dict) -> list[dict]:
    """The finding blocks of a cached paper, read from its folder (all fields: offsets, generator)."""
    folder = PROJECT / c["paper"] if c["group"] == "top" else PROJECT / c["group"] / c["paper"]
    f = folder / "forensic_review_rng" / "findings.v2.json"
    out = []
    for x in json.loads(f.read_text())["findings"] if f.exists() else []:
        if x.get("producer") == "rng_track":
            out += (x.get("computed") or {}).get("blocks", [])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--show", nargs="?", const="bad", default=None)
    a = ap.parse_args()
    (build if a.cmd == "build" else score)(a)


if __name__ == "__main__":
    main()
