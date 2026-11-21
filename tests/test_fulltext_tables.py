"""Tables from a paper's own full text: JATS/Elsevier XML, HTML and PDF pages."""

import numpy as np

from rngdetect.sources import registry
from rngdetect.sources.fulltext_tables import extract_html, extract_xml

from test_europepmc import _article, _table


def _seeded(n=20, seed=42):
    np.random.seed(seed)
    return np.random.uniform(10, 50, n)


def test_jats_xml_table_column(tmp_path):
    vals = _seeded()
    xml = _article("PMC9", _table(["id", "volume"], [[i, f"{v:.3f}"] for i, v in enumerate(vals)]))
    p = tmp_path / "paper.xml"
    p.write_text(xml)
    seqs = registry.extract(p)
    col = [s for s in seqs if s.provenance.family == "volume"]
    assert col and np.allclose(col[0].values, np.round(vals, 3))
    assert col[0].provenance.source_kind == "xml_table" and col[0].ordered


def test_elsevier_cals_table_outside_table_wrap(tmp_path):
    vals = _seeded(12, 7)
    rows = "".join(f"<row><entry>{i}</entry><entry>{v:.2f}</entry></row>" for i, v in enumerate(vals))
    xml = ('<full-text-retrieval-response xmlns:ce="http://www.elsevier.com/xml/common/dtd"><ce:table id="t1">'
           '<ce:label>Table 1</ce:label><tgroup cols="2"><thead><row><entry>n</entry><entry>dose</entry></row></thead>'
           f'<tbody>{rows}</tbody></tgroup></ce:table></full-text-retrieval-response>')
    p = tmp_path / "els.xml"
    p.write_text(xml)
    col = [s for s in extract_xml(p) if s.provenance.family == "dose"]
    assert col and np.allclose(col[0].values, np.round(vals, 2))


def test_html_table(tmp_path):
    vals = _seeded(15, 3)
    body = "".join(f"<tr><td>{i}</td><td>{v:.2f}</td></tr>" for i, v in enumerate(vals))
    p = tmp_path / "paper.html"
    p.write_text(f"<html><body><table><caption>T1</caption><thead><tr><th>id</th><th>score</th></tr></thead>"
                 f"<tbody>{body}</tbody></table></body></html>")
    col = [s for s in extract_html(p) if s.provenance.family == "score"]
    assert col and np.allclose(col[0].values, np.round(vals, 2))
    assert col[0].provenance.source_kind == "html_table"


def test_pdf_text_table_without_rules(tmp_path):
    """A journal-style table with no ruling lines: the column is rebuilt from aligned words."""
    import fitz
    vals = _seeded(14, 5489)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Table 2: Comparative results.", fontsize=9)
    for i, v in enumerate(vals):
        y = 90 + 12 * i
        page.insert_text((72, y), f"{i + 1}", fontsize=9)
        s = f"{v:.2f}"
        page.insert_text((240 - fitz.get_text_length(s, fontsize=9), y), s, fontsize=9)   # right-aligned
        page.insert_text((300, y), f"{(v * 1.3):.1f}", fontsize=9)
    p = tmp_path / "t.pdf"
    doc.save(p)
    seqs = [s for s in registry.extract(p) if s.provenance.source_kind == "pdf_table"]
    assert any(len(s) == 14 and np.allclose(s.values, np.round(vals, 2)) for s in seqs)
    assert all(s.ordered for s in seqs)


def test_each_table_is_read_once_whatever_the_heap_looks_like():
    """Tables in a table-wrap were sometimes read twice, and bare tables sometimes skipped: the reader
    remembered them by id(), and lxml reuses the ids of element proxies it has dropped."""
    import gc

    from lxml import etree

    from rngdetect.sources.fulltext_tables import grids_from_tree
    row = "".join(f"<tr><td>{i}</td><td>{i * 1.5 + 0.25}</td></tr>" for i in range(12))
    wraps = "".join(f'<table-wrap id="t{k}"><label>Table {k}</label><table>{row}</table></table-wrap>' for k in range(30))
    bare = "".join(f"<table>{row}</table>" for _ in range(30))
    nested = f"<table><tr><td><table>{row}</table></td><td>x</td></tr>{row}</table>"
    xml = f"<article><body>{wraps}{bare}{nested}</body></article>".encode()
    counts = set()
    for _ in range(25):
        root = etree.fromstring(xml)
        junk = [object() for _ in range(1000)]          # churn the allocator between runs
        del junk
        gc.collect()
        grids = grids_from_tree(root)
        counts.add((len(grids), len({g.table_id for g in grids if g.table_id[1:].isdigit()})))
    assert counts == {(61, 30)}                          # 30 wrapped + 30 bare + the outer nested table


def _ruleless_table_pdf(tmp_path, vals):
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    for i, v in enumerate(vals):
        y = 90 + 12 * i
        page.insert_text((72, y), f"{i + 1}", fontsize=9)
        s = f"{v:.2f}"
        page.insert_text((240 - fitz.get_text_length(s, fontsize=9), y), s, fontsize=9)
    p = tmp_path / "t.pdf"
    doc.save(p)
    return p


def test_pdf_table_column_records_its_word_boxes(tmp_path):
    """Each value's word box, and the column's extent, so a match can be marked on the page."""
    vals = _seeded(14, 5489)
    p = _ruleless_table_pdf(tmp_path, vals)
    col = next(s for s in registry.extract(p) if s.provenance.source_kind == "pdf_table" and len(s) == 14)
    boxes = col.provenance.extra["boxes"]
    assert len(boxes) == 14 and all(b[0] < b[2] <= 240.5 and b[1] < b[3] for b in boxes)
    assert [b[1] for b in boxes] == sorted(b[1] for b in boxes)          # top to bottom, like the values
    x0, y0, x1, y1 = col.provenance.bbox
    assert (x0, y0) == (min(b[0] for b in boxes), boxes[0][1]) and (x1, y1) == (max(b[2] for b in boxes), boxes[-1][3])


def test_pdf_table_hit_is_anchored_to_its_matched_cells(tmp_path):
    """A corpus hit keeps only the column's label; the exporter reads the column again from the PDF
    and boxes the matched values (obs_start:obs_end), not the whole column."""
    from rngdetect.report.workbench import _page_bbox_anchor
    vals = _seeded(14, 5489)
    p = _ruleless_table_pdf(tmp_path, vals)
    col = next(s for s in registry.extract(p) if s.provenance.source_kind == "pdf_table" and len(s) == 14)
    boxes = col.provenance.extra["boxes"]
    hit = {"source_kind": "pdf_table", "locator": "page 1", "family": col.provenance.family, "kind": "ordered",
           "obs_start": 3, "obs_end": 11, "observed": [float(v) for v in col.values[3:11]], "bbox": None}
    anchor, problem = _page_bbox_anchor(hit, p)
    assert problem is None and anchor["page"] == 1
    x0, y0, x1, y1 = anchor["bbox"]
    assert abs(y0 - (boxes[3][1] - 3)) < 0.01 and abs(y1 - (boxes[10][3] + 3)) < 0.01   # 3 pt padding
    assert x0 < boxes[3][0] and x1 > boxes[3][2]


def test_pdf_table_hit_falls_back_to_its_page(tmp_path):
    """Values that cannot be found again (a different PDF, a changed extractor) still jump to the page."""
    from rngdetect.report.workbench import _page_bbox_anchor
    p = _ruleless_table_pdf(tmp_path, _seeded(14, 5489))
    hit = {"source_kind": "pdf_table", "locator": "page 1", "family": "p1 col@x999 y1", "kind": "ordered",
           "obs_start": 0, "obs_end": 8, "observed": [1.0] * 8, "bbox": None}
    anchor, problem = _page_bbox_anchor(hit, p)
    assert anchor == {"kind": "page_bbox", "file": "t.pdf", "page": 1}
    assert problem == "the page is known but not the extent of the matched values"


def test_pdf_table_finding_boxes_every_matched_column(tmp_path):
    """One finding (page, generator, seed) can cover several matched columns: each gets a box."""
    import fitz
    from rngdetect.report.workbench import _figure_row
    vals = _seeded(14, 5489)
    doc = fitz.open()
    page = doc.new_page()
    for i, v in enumerate(vals):
        y = 90 + 12 * i
        for right, scale in ((200, 1.0), (320, 2.0)):
            s = f"{v * scale:.2f}"
            page.insert_text((right - fitz.get_text_length(s, fontsize=9), y), s, fontsize=9)
    p = tmp_path / "t.pdf"
    doc.save(p)
    cols = sorted((s for s in registry.extract(p) if s.provenance.source_kind == "pdf_table" and len(s) == 14),
                  key=lambda s: s.provenance.bbox[0])
    cols = [c for i, c in enumerate(cols) if i == 0 or c.provenance.family.split()[1] != cols[i - 1].provenance.family.split()[1]]
    assert len({c.provenance.family for c in cols}) >= 2
    base = {"source_kind": "pdf_table", "locator": "page 1", "kind": "ordered", "tier": 1, "generator": "numpy_legacy:uniform",
            "seed": 5489, "axis": "column", "scope": "family", "role_hint": "data", "obs_start": 0, "obs_end": 14, "n": 14,
            "a": 10.0, "b": 40.0, "r": 1.0, "fisher_z": 20.0, "rel_resid": 1e-4, "excess_bits": 40.0, "log10_chance": -12.0,
            "snippet": "np.random.seed(5489)", "loc": None, "scale": None, "bbox": None, "file": str(p)}
    hits = [dict(base, family=c.provenance.family, offset=k * 14, observed=[float(v) for v in c.values],
                 generated=[float(v) for v in c.values], max_abs_resid=0.0, n_clipped=0, extra={}, context={})
            for k, c in enumerate(cols[:2])]
    row = _figure_row(hits, p, "0", "x")
    assert len(row["anchors"]) == 2 and all(a.get("bbox") and a["page"] == 1 for a in row["anchors"])
    assert row["anchors"][0]["bbox"][0] < row["anchors"][1]["bbox"][0]
