"""Standalone table reviewer: grid re-extraction, cell placement, end-to-end page build."""

import csv
import json
import xml.etree.ElementTree as ET

from test_europepmc import _article, _shard_articles, _write_shard

from rngdetect.match import gpu
from rngdetect.report.table_review import build, hit_cells, table_wraps, write_html


def _wide_article():
    head = "".join(f"<th>c{j}</th>" for j in range(10))
    rows = "".join("<tr><td>r%d</td>%s</tr>" % (i, "".join(f"<td>{i * 10 + j}.5</td>" for j in range(9)))
                   for i in range(3))
    tw = (f'<table-wrap id="tw"><label>Table 2</label><caption><p>Wide</p></caption><table><thead><tr>{head}</tr></thead>'
          f'<tbody>{rows}</tbody></table><table-wrap-foot><fn><p>Values were simulated.</p></fn></table-wrap-foot></table-wrap>')
    return ET.fromstring(_article("PMC9", tw))


def test_table_wraps_keeps_footnote_and_header_rows():
    t = table_wraps(_wide_article())["tw"]
    assert t["label"] == "Table 2" and "simulated" in t["foot"]
    assert t["header_rows"] == 1 and len(t["cells"]) == 4 and len(t["cells"][0]) == 10


def test_hit_cells_for_column_and_row_hits():
    t = table_wraps(_wide_article())["tw"]
    col_hit = {"axis": "column", "obs_start": 1, "observed": [10.5, 20.5],
               "context": {"col": 2, "rows": [2, 3, 4], "part": "value"}}
    assert hit_cells(col_hit, t["cells"], t["header_rows"]) == [[2, 1], [3, 1]]
    row_hit = {"axis": "row", "obs_start": 0, "observed": [20.5 + j for j in range(9)],
               "context": {"row": 4, "part": "value"}}
    cells = hit_cells(row_hit, t["cells"], t["header_rows"])
    assert cells[0] == [3, 1] and cells[-1] == [3, 9]


def test_build_places_every_hit_value(small_index_dir, tmp_path):
    from rngdetect.corpus.europepmc import run
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_shard(corpus / "PMC1_PMC3.xml.gz", _shard_articles())
    run(tmp_path / "out", corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=gpu.available(), nice=0,
        log=lambda *a: None)
    tri = tmp_path / "triage.csv"
    with tri.open("w", newline="") as f:
        w = csv.DictWriter(f, ["pmcid", "category", "note", "title"])
        w.writeheader()
        w.writerow({"pmcid": "PMC1", "category": "C. measured", "note": "n1", "title": "T1"})
    data = build(tmp_path / "out", tri, None, corpus, jobs=1)
    assert data["n_hits"] >= 1 and data["cells_total"] > 0
    assert data["cells_placed"] == data["cells_total"]
    a = next(a for a in data["articles"] if a["pmcid"] == "PMC1")
    assert a["category"] == "C" and a["auto_note"] == "n1" and a["tables"][0]["cells"]
    out = tmp_path / "r.html"
    write_html(data, out)
    s = out.read_text()
    i = s.index("const DATA = ") + len("const DATA = ")
    j = s.index(";\nconst VERDICTS")
    assert json.loads(s[i:j].replace("<\\/", "</"))["n_articles"] == data["n_articles"]
