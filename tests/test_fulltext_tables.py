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
