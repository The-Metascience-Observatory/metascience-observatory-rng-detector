"""SPSS streams read from an SPSS export, on a synthetic export (no SPSS needed)."""

import numpy as np
import pytest

pyreadstat = pytest.importorskip("pyreadstat")
import pandas as pd

from rngdetect.generators import SPEC_BY_NAME, STREAM_SPECS, generate_many, spss
from rngdetect.index.build import build_index
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.report import replay, workbench
from rngdetect.sources.model import Provenance, Sequence

SEEDS = [2000000, 42, 20000000]
L = 4000


def _stream(tag, fam, seed):
    g = np.random.default_rng(hash((tag, fam, seed)) % 2**32)
    return g.random(L) if fam == "uniform" else g.standard_normal(L)


@pytest.fixture
def export(tmp_path, monkeypatch):
    d = tmp_path / "spss_export"
    d.mkdir()
    for tag in ("mc", "mt"):
        for fam in ("uniform", "normal"):
            for s in SEEDS:
                for fn in (fam, "rv" + fam):
                    pyreadstat.write_sav(pd.DataFrame({"v": _stream(tag, fam, s)}), str(d / f"spss_{tag}_{fn}_{s}.sav"))
    pyreadstat.write_sav(pd.DataFrame({"v": _stream("mc", "uniform", 2000000)}), str(d / "spss_session_rvuniform.sav"))
    (d / "SPSS_VERSION.txt").write_text("test\n")
    monkeypatch.setenv("RNGDETECT_SPSS_EXPORT", str(d))
    spss._load.cache_clear()
    yield d
    spss._load.cache_clear()


def test_specs_and_export_seeds(export):
    names = {s.name for s in STREAM_SPECS if s.generator.startswith("spss_")}
    assert names == {"spss_mc:uniform", "spss_mc:normal", "spss_mt:normal"}    # MT uniform = numpy_legacy
    spec = SPEC_BY_NAME["spss_mc:normal"]
    assert spec.index_seeds([1, 42]) == sorted(SEEDS)          # the export decides, incl. 20000000
    got = generate_many(spec, [42, 2000000], 100)
    assert np.array_equal(got[0], _stream("mc", "normal", 42)[:100])
    with pytest.raises(RuntimeError):
        generate_many(spec, [7], 10)


def test_without_export_specs_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("RNGDETECT_SPSS_EXPORT", str(tmp_path / "none"))
    spss._load.cache_clear()
    spec = SPEC_BY_NAME["spss_mt:normal"]
    assert spec.index_seeds([1, 2]) == [1, 2]
    with pytest.raises(RuntimeError):                          # build_index catches this and skips
        generate_many(spec, [1], 10)


def test_snippets_and_report_tables():
    for spec in STREAM_SPECS:
        if spec.generator.startswith("spss_"):
            assert spec.snippet(7)
            assert spec.generator in replay._PRELUDE and spec.generator in workbench._GEN_PHRASE
            assert (spec.generator, spec.family) in replay._CALL
    assert "fresh SPSS session" in SPEC_BY_NAME["spss_mc:uniform"].snippet(2000000)
    assert "MTINDEX=42" in SPEC_BY_NAME["numpy_legacy:uniform"].snippet(42)


def test_spss_column_found(export, tmp_path):
    d = tmp_path / "index"
    specs = [s for s in STREAM_SPECS if s.generator.startswith("spss_")]
    build_index(d, seeds=[1], raw_length=L, fp_length=L, jobs=1, specs=specs, log=lambda *a: None)
    ix = StreamIndex(d)
    z = _stream("mc", "normal", 2000000)[:60]                  # a fresh session: RV.NORMAL(100, 15)
    seq = Sequence(np.round(100 + 15 * z, 2), True, Provenance("tabular", "f.sav", "", "iq", "column"), 0.005, "data")
    blocks = match_ordered(seq, ix)
    assert blocks
    assert ix.spec(blocks[0].stream_id).name == "spss_mc:normal" and ix.seed(blocks[0].stream_id) == 2000000
