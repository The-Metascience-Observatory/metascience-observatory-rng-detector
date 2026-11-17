"""Collect the text a triage needs for each paper folder into one short file, with no AI.

For each paper folder it writes <paper>/forensic_review_rng/triage_context.md:
  - title, journal, year, DOI;
  - the matched values: the replay kit's block table (where, generator, seed, map, how many);
  - every table caption and supplementary-file caption;
  - the Methods (trimmed), the data availability statement;
  - every sentence that mentions simulated, random, synthetic, seed, hypothetical, illustrative,
    example values (with its section title);
  - for findings in a figure of the PDF: every figure caption, the text printed near the matched
    plot, the matched axis / generator / count, and two pictures next to the context file,
    `triage_fig_<n>.png` (the plot, matched region boxed in red) and `triage_page_<n>.png`.

usage: python scripts/triage_extract.py SCREEN_DIR [--only LIST] [--max-chars N]
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rngdetect.sources.jats_tables import fix_text  # noqa: E402

KEYWORDS = re.compile(r"simulat|random|synthetic|\bseed|hypothetic|illustrat|for example|example data|"
                      r"artificial(ly)? generated|generated data|dummy|placeholder|mock|fictitious|"
                      r"monte carlo|bootstrap|matlab|python|numpy|rand\(|rnorm|runif", re.I)
MAX = int(sys.argv[sys.argv.index("--max-chars") + 1]) if "--max-chars" in sys.argv else 14000


def text(el):
    return " ".join(fix_text("".join(el.itertext())).split()) if el is not None else ""


def sentences(s):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(])", s)


def sec_title(sec):
    t = sec.find("title")
    return text(t) if t is not None else ""


def figure_section(paper: Path, root) -> list[str]:
    """Figure findings (page + box anchors in findings.v2.json): pictures and nearby text."""
    fpath = paper / "forensic_review_rng" / "findings.v2.json"
    if not fpath.exists():
        return []
    rows = [r for r in json.loads(fpath.read_text()).get("findings", [])
            if any(a.get("kind") == "page_bbox" for a in r.get("anchors", []))
            or (r.get("inputs") or {}).get("page") is not None and "table_grid" not in (r.get("computed") or {})]
    if not rows:
        return []
    out = ["## Figure findings (look at the pictures)", ""]
    try:
        import fitz
    except ImportError:
        fitz = None
    for n, r in enumerate(rows, 1):
        inp = r.get("inputs") or {}
        blocks = (r.get("computed") or {}).get("blocks") or []
        axes = sorted({b.get("axis") for b in blocks if b.get("axis")})
        gens = sorted({str(b.get("generator")) for b in blocks})
        out.append(f"### Figure finding {n}: page {inp.get('page')}, {r.get('location', '')}")
        out.append(f"- matched: {inp.get('n_values')} values in {inp.get('n_blocks')} block(s) on axis "
                   f"{', '.join(axes) or '?'}; generator {', '.join(gens)}, seed {inp.get('seed')}; tier {inp.get('tier')}")
        lens = [b.get("n") for b in blocks if b.get("n")]
        if lens and max(lens) < 20:
            out.append("- flag: only short series (under 20 points each)")
        if {"x", "y"} <= set(axes):
            out.append("- flag: both axes of the plot matched (a generated point cloud?)")
        anc = next((a for a in r.get("anchors", []) if a.get("kind") == "page_bbox"), None)
        pdf = paper / (anc or {}).get("file", inp.get("file") or "")
        if fitz is None or not pdf.is_file() or not inp.get("page"):
            out.append("- (no picture: PDF or page not available)")
            out.append("")
            continue
        try:
            doc = fitz.open(str(pdf))
            page = doc[int(inp["page"]) - 1]
            if anc and anc.get("bbox"):
                box = fitz.Rect(anc["bbox"])
                clip = fitz.Rect(box.x0 - 120, box.y0 - 90, box.x1 + 120, box.y1 + 90) & page.rect
                near = " ".join(page.get_text("text", clip=fitz.Rect(box.x0 - 200, box.y0 - 150, box.x1 + 200,
                                                                     box.y1 + 250) & page.rect).split())
                page.draw_rect(box, color=(1, 0, 0), width=1.2)
            else:
                clip, near = page.rect, ""
            page.get_pixmap(dpi=140, clip=clip).save(paper / "forensic_review_rng" / f"triage_fig_{n}.png")
            page.get_pixmap(dpi=80).save(paper / "forensic_review_rng" / f"triage_page_{n}.png")
            out.append(f"- pictures: `forensic_review_rng/triage_fig_{n}.png` (matched region boxed in red), "
                       f"`forensic_review_rng/triage_page_{n}.png` (whole page)")
            if near:
                out.append(f"- text printed near the plot: {near[:900]}")
        except Exception as e:  # noqa: BLE001
            out.append(f"- (picture failed: {type(e).__name__}: {e})")
        out.append("")
    if root is not None:
        caps = [f"- **{text(f.find('label'))}** {text(f.find('caption'))[:600]}" for f in root.iter("fig")]
        out += ["### All figure captions", ""] + (caps[:30] or ["(none)"]) + [""]
    return out


def extract(paper: Path) -> str:
    md = json.loads((paper / "metadata.json").read_text()) if (paper / "metadata.json").exists() else {}
    xml = next(iter(sorted(paper.glob("*.xml"))), None)
    root = ET.parse(xml).getroot() if xml else None
    out = [f"# Triage context: {paper.name}", "",
           f"- **Title:** {md.get('title', '')}",
           f"- **Journal / year:** {md.get('journal', '')}, {md.get('year', '')}",
           f"- **DOI:** {md.get('doi', '')}", ""]
    kit = paper / "forensic_review_rng" / "replay" / "README.md"
    out += ["## What matched (replay kit)", ""]
    if kit.exists():
        rows = [l for l in kit.read_text().splitlines() if l.startswith("| F") or l.startswith("| block")]
        res = [l for l in kit.read_text().splitlines() if l.startswith("| `python") or l.startswith("| `Rscript")]
        out += res + [""] + rows[:41] + ([f"... {len(rows) - 41} more blocks"] if len(rows) > 41 else [])
    else:
        out.append("(no replay kit)")
    out.append("")
    if root is None:
        return "\n".join(out + ["(no article XML)"])
    body = root.find(".//body")
    caps = []
    for tw in root.iter("table-wrap"):
        caps.append(f"- **{text(tw.find('label'))}** {text(tw.find('caption'))[:400]}")
        foot = text(tw.find("table-wrap-foot"))
        if foot:
            caps.append(f"  - footnote: {foot[:300]}")
    for sm in root.iter("supplementary-material"):
        c = (text(sm.find("label")) + " " + text(sm.find("caption"))).strip()
        if c:
            caps.append(f"- **Supplementary:** {c[:300]}")
    out += figure_section(paper, root)
    out += ["## Table and supplementary captions", ""] + (caps or ["(none)"]) + [""]
    methods, avail = [], []
    for sec in root.iter("sec"):
        t = sec_title(sec).lower()
        st = (sec.get("sec-type") or "").lower()
        if ("method" in t or "material" in t or "method" in st) and not methods:
            methods.append(text(sec)[:3000])
        if "availab" in t or "availab" in st:
            avail.append(text(sec)[:800])
    for n in root.iter("notes"):
        t = text(n)
        if "availab" in t.lower()[:200]:
            avail.append(t[:800])
    for fn in root.iter("custom-meta"):
        t = text(fn)
        if "availab" in t.lower():
            avail.append(t[:800])
    out += ["## Data availability", ""] + (avail[:2] or ["(none found)"]) + [""]
    out += ["## Methods (start)", ""] + (methods or ["(no Methods section found)"]) + [""]
    hits = []
    if body is not None:
        for sec in body.iter("sec"):
            title = sec_title(sec)
            for p in sec.findall("p"):
                for s in sentences(text(p)):
                    if KEYWORDS.search(s) and len(s) < 600:
                        hits.append(f"- ({title[:60]}) {s}")
    abstract = text(root.find(".//abstract"))
    hits = [f"- (Abstract) {s}" for s in sentences(abstract) if KEYWORDS.search(s)] + list(dict.fromkeys(hits))
    out += ["## Sentences about simulation, randomness, software", ""] + (hits[:60] or ["(none)"]) + [""]
    s = "\n".join(out)
    return s if len(s) <= MAX else s[:MAX] + "\n\n(truncated; open the article XML for more)"


if __name__ == "__main__":
    screen = Path(sys.argv[1])
    only = set(Path(sys.argv[sys.argv.index("--only") + 1]).read_text().split()) if "--only" in sys.argv else None
    folders = [d for d in screen.iterdir() if d.is_dir() and not d.is_symlink() and (d / "metadata.json").exists()]
    folders += [d for g in screen.iterdir() if g.is_dir() and not (g / "metadata.json").exists() and not g.is_symlink()
                for d in g.iterdir() if d.is_dir() and (d / "metadata.json").exists()]
    n = 0
    for d in sorted(folders, key=lambda d: d.name):
        if only and d.name not in only:
            continue
        (d / "forensic_review_rng").mkdir(exist_ok=True)
        (d / "forensic_review_rng" / "triage_context.md").write_text(extract(d))
        n += 1
    print(f"wrote {n} triage_context.md files")
