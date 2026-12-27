"""A screen stops at the start, not file by file, when a spreadsheet reader is missing."""
from types import SimpleNamespace

import pytest

from rngdetect import cli
from rngdetect.sources import registry, tabular


def _hide_calamine(monkeypatch):
    import importlib.util as iu
    real = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda n, *a: None if n == "python_calamine" else real(n, *a))


def test_all_readers_present():
    registry.require_spreadsheet_readers()


def test_missing_reader_stops_corpus_run_and_screen(monkeypatch):
    _hide_calamine(monkeypatch)
    ran = []
    with pytest.raises(SystemExit, match="python-calamine"):
        cli._corpus_run(SimpleNamespace(cpu=True), lambda: ran.append(1))
    with pytest.raises(SystemExit, match="python-calamine"):
        cli.cmd_screen(SimpleNamespace())
    assert not ran


def test_workbook_openpyxl_rejects_is_read_with_calamine(tmp_path, monkeypatch):
    import pandas as pd
    p = tmp_path / "a.xlsx"
    pd.DataFrame({"x": [1.25, 2.5, 3.75]}).to_excel(p, index=False)
    real, engines = pd.read_excel, []

    def read(*a, engine=None, **k):
        engines.append(engine)
        if engine == "openpyxl":
            raise ValueError("bad styles")
        return real(*a, engine=engine, **k)

    monkeypatch.setattr(tabular.pd, "read_excel", read)
    df = next(iter(tabular._read(p).values()))
    assert engines == ["openpyxl", "calamine"] and [float(v) for v in df[0][1:]] == [1.25, 2.5, 3.75]
