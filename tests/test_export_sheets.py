"""Spreadsheet hits exported as workbench rows anchored by cell (findings-v2, producer `rng_track`).

The cell mapping tests run anywhere; the row/document tests need the toolkit importable
(PYTHONPATH=<toolkit>/src:<this checkout>).
"""

import json

import numpy as np
import pytest

from rngdetect.report import workbench
from rngdetect.sources import tabular


def _workbook(path, values, blank_at=(), lead_blank_rows=1, sheet="Data"):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    r = lead_blank_rows + 1
    ws.cell(r, 1, "id")
    ws.cell(r, 2, "weight")
    k = 0
    for i, v in enumerate(values):
        row = r + 1 + i + sum(1 for b in blank_at if b <= i)
        ws.cell(row, 1, i + 1)
        ws.cell(row, 2, float(v))
        k += 1
    wb.save(path)


def _hit(path, sheet, cells, values, obs_start=0, obs_end=None, family="weight"):
    obs_end = len(values) if obs_end is None else obs_end
    return {"tier": 1, "kind": "ordered", "source_kind": "tabular", "file": str(path),
            "locator": f"sheet {sheet}" if sheet else "", "family": family, "axis": "column",
            "scope": "family", "role_hint": "data", "generator": "numpy_legacy:normal:even", "seed": 42,
            "offset": 0, "n": obs_end - obs_start, "obs_start": obs_start, "obs_end": obs_end,
            "a": 0.0, "b": 1.0, "r": 1.0, "rel_resid": 1e-12, "excess_bits": 300.0, "log10_chance": -90.0,
            "observed": list(values[obs_start:obs_end]), "generated": list(values[obs_start:obs_end]),
            "loc": None, "scale": None, "observed_data_units": None, "max_abs_resid": 1e-12, "n_clipped": 0,
            "fisher_z": 50.0, "member_indices": None, "bbox": None,
            "extra": {}, "context": {"pmcid": "PMC1", "shard": "u", "file": path.name, "sheet": sheet,
                                     "cells": cells}}


def test_ranges_merge_runs():
    assert workbench._ranges([(1, 1), (2, 1), (3, 1)]) == ["B2:B4"]
    assert workbench._ranges([(1, 1), (2, 1), (4, 1)]) == ["B2:B3", "B5"]
    assert workbench._ranges([(0, 0), (0, 1), (0, 2)]) == ["A1:C1"]
    assert workbench._a1(0, 26) == "AA1"


def test_cells_found_through_blank_rows(tmp_path):
    vals = np.round(np.random.RandomState(0).normal(70, 5, 30), 3)
    p = tmp_path / "s.xlsx"
    _workbook(p, vals, blank_at=(10,), lead_blank_rows=2)
    cells = tabular.sequence_cells(p, "Data", "col 2")
    assert [v for _, _, v in cells] == pytest.approx(list(vals))
    picked, exact = workbench._sheet_block_cells(_hit(p, "Data", "col 2", list(vals), 5, 25), p)
    assert exact
    # header on row 3 (two blank rows), values from row 4, one blank row after the 10th value
    assert workbench._ranges(picked) == ["B9:B13", "B15:B29"]


def test_wrong_values_are_marked_approximate(tmp_path):
    vals = np.round(np.random.RandomState(1).normal(0, 1, 20), 4)
    p = tmp_path / "s.xlsx"
    _workbook(p, vals)
    h = _hit(p, "Data", "col 2", list(vals + 1.0))
    _, exact = workbench._sheet_block_cells(h, p)
    assert not exact


def test_csv_cells(tmp_path):
    vals = np.round(np.random.RandomState(2).uniform(0, 1, 15), 5)
    p = tmp_path / "d.csv"
    p.write_text("title line\n\nx,y\n" + "\n".join(f"{i},{v}" for i, v in enumerate(vals)) + "\n")
    picked, exact = workbench._sheet_block_cells(_hit(p, None, "col 2", list(vals)), p)
    assert exact and workbench._ranges(picked) == ["B4:B18"]


tk = pytest.importorskip("forensic_metascience_ai_toolkit.core.prompts")


def test_sheet_row_validates_and_anchors(tmp_path):
    if "rng_track" not in tk.PRODUCERS:
        pytest.skip("toolkit predates rng_track")
    paper = tmp_path / "proj" / "10.1--x"
    (paper / workbench.SUPPLEMENT_DIR).mkdir(parents=True)
    (paper / "metadata.json").write_text(json.dumps({"title": "T", "doi": "10.1/x"}))
    vals = np.round(np.random.RandomState(3).normal(5, 1, 40), 3)
    p = paper / workbench.SUPPLEMENT_DIR / "S1.xlsx"
    _workbook(p, vals, lead_blank_rows=0)
    result = {"file": str(p), "hits": [_hit(p, "Data", "col 2", list(vals))],
              "analysed_at": "2026-11-10T00:00:00+00:00", "sequence_stats": {"tabular": {"n_ge_8": 2}},
              "n_sequences": 2}
    doc, meta = workbench.build_document(paper, [result])
    workbench.validate_document(doc)
    (row,) = doc["findings"]
    (a,) = row["anchors"]
    assert a == {"kind": "table_cell", "file": "supplementary/S1.xlsx", "cells": ["B2:B41"],
                 "label": "weight", "approximate": False, "sheet": "Data"}
    assert row["inputs"]["cells_exact"] and "B2:B41" in row["location"]
    assert "anchor_problem" not in row
    assert doc["channels"]["rng_track"]["state"] == "ran"
    assert meta["inputs"][0]["file"] == "supplementary/S1.xlsx"


def test_triage_note_only_on_table_rows():
    doc = {"findings": [{"inputs": {}, "computed": {"table_grid": {}}, "notes": "n1"},
                        {"inputs": {}, "computed": {}, "notes": "n2"}]}
    workbench._add_triage_note(doc, {"category": "C. presented as measured data", "note": ""})
    assert doc["findings"][0]["notes"].startswith("Preliminary triage by Claude")
    assert doc["findings"][1]["notes"] == "n2"


def test_sheet_name_with_trailing_space(tmp_path):
    vals = np.round(np.random.RandomState(4).normal(0, 1, 12), 4)
    p = tmp_path / "t.xlsx"
    _workbook(p, vals, sheet="Figure S13B ")
    h = _hit(p, "Figure S13B ", "col 2", list(vals))
    assert workbench._sheet_name(h) == "Figure S13B "
    picked, exact = workbench._sheet_block_cells(h, p)
    assert exact and workbench._ranges(picked) == ["B3:B14"]
