"""Word tables (.docx, .doc) and Stata .dta files as inputs."""

import shutil

import numpy as np
import pandas as pd
import pytest

import rngdetect.screen as screen
from rngdetect.sources import docx_tables, registry


def _seeded(seed=42, n=40):
    np.random.seed(seed)
    return np.round(np.random.normal(50, 8, n), 3)


def _docx(path, values, extra_table=True):
    import docx
    d = docx.Document()
    d.add_paragraph("Supplementary Table 1. Scores by participant.")
    t = d.add_table(rows=1, cols=3)
    for c, h in zip(t.rows[0].cells, ("Participant", "Condition", "Score")):
        c.text = h
    for i, v in enumerate(values):
        cells = t.add_row().cells
        cells[0].text, cells[1].text, cells[2].text = f"P{i + 1}", "A" if i % 2 else "B", f"{v:.3f}"
    if extra_table:                                    # a text-only table gives nothing
        t2 = d.add_table(rows=2, cols=2)
        t2.rows[0].cells[0].text, t2.rows[1].cells[1].text = "Item", "Strongly agree"
    d.save(path)


def test_docx_table_column_is_read_and_matched(small_index_dir, tmp_path):
    vals = _seeded()
    p = tmp_path / "Supplement.docx"
    _docx(p, vals)
    seqs = registry.extract(p)
    assert {s.provenance.source_kind for s in seqs} == {"docx_table"}
    col = [s for s in seqs if len(s.values) == len(vals)]
    assert col and np.allclose(col[0].values, vals)
    screen._INDEX = None
    res = screen.screen_file(p, small_index_dir)
    assert res["error"] is None and {h["seed"] for h in res["hits"] if h["tier"] == 1} == {42}


def test_word_lock_files_and_broken_documents_give_nothing(tmp_path):
    (tmp_path / "~$pplement.docx").write_bytes(b"\x00" * 162)
    (tmp_path / "._Supplement.docx").write_bytes(b"\x00\x05\x16\x07")
    assert docx_tables.extract(tmp_path / "~$pplement.docx") == []
    assert docx_tables.extract(tmp_path / "._Supplement.docx") == []
    (tmp_path / "broken.docx").write_bytes(b"not a zip")
    assert docx_tables.extract(tmp_path / "broken.docx") == []
    with pytest.raises(Exception):
        docx_tables.extract(tmp_path / "broken.docx", raise_errors=True)


@pytest.mark.skipif(shutil.which("soffice") is None and shutil.which("libreoffice") is None, reason="no LibreOffice")
def test_doc_is_converted_and_read(tmp_path):
    import subprocess
    vals = _seeded(7, 20)
    rows = "".join(f"<tr><td>P{i + 1}</td><td>A</td><td>{v:.3f}</td></tr>" for i, v in enumerate(vals))
    (tmp_path / "old.html").write_text("<html><body><table border=1><tr><th>Participant</th><th>Condition</th>"
                                       f"<th>Score</th></tr>{rows}</table></body></html>")
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    subprocess.run([soffice, f"-env:UserInstallation=file://{tmp_path}/prof", "--headless", "--convert-to",
                    "doc:MS Word 97", "--outdir", str(tmp_path), str(tmp_path / "old.html")],
                   capture_output=True, timeout=120)
    doc = tmp_path / "old.doc"
    if not doc.is_file():
        pytest.skip("LibreOffice could not write a .doc here")
    seqs = docx_tables.extract(doc)
    assert any(len(s.values) == 20 and np.allclose(s.values, vals) for s in seqs)
    assert all(s.provenance.file == str(doc) for s in seqs)


def test_stata_dta_column_is_read_and_matched(small_index_dir, tmp_path):
    pytest.importorskip("pyreadstat")
    vals = _seeded(123, 50)
    p = tmp_path / "study1.dta"
    pd.DataFrame({"id": np.arange(50), "cond": np.arange(50) % 2, "score": vals}).to_stata(p, write_index=False)
    seqs = registry.extract(p)
    assert any(len(s.values) == 50 and np.allclose(s.values, vals, atol=1e-6) for s in seqs)
    screen._INDEX = None
    res = screen.screen_file(p, small_index_dir)
    assert res["error"] is None and {h["seed"] for h in res["hits"] if h["tier"] == 1} == {123}
