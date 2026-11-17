"""Regression tests for the 2026-11 code review: number parsing in the readers, the per-file time
limit, the native tier's bookkeeping, and small crashes."""

import importlib.util
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from rngdetect import config, screen
from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.index.build import build_index
from rngdetect.index.lookup import StreamIndex
from rngdetect.sources import tabular
from rngdetect.sources.jats_tables import _cell_text, parse_cell
from rngdetect.sources.model import Provenance, Sequence

VALUES = np.random.default_rng(1).normal(0, 1, 40).round(3)


# ---------------------------------------------------------------- table cells
@pytest.mark.parametrize("cell, value, decimals", [
    ("1.5e-3", 0.0015, 4), ("1.2E-05", 1.2e-05, 6), ("3.4 × 10−5", 3.4e-05, 6), ("3.4 x 10^-5", 3.4e-05, 6),
    ("0,85", 0.85, 2), ("12,5", 12.5, 1), ("1,234", 1234.0, 0), ("1,234,567.8", 1234567.8, 1),
    ("1 234.5", 1234.5, 1), ("1 234", 1234.0, 0), ("2 x 10 mm", 2.0, 0), ("−1.2", -1.2, 1),
])
def test_parse_cell_notations(cell, value, decimals):
    v, d, _, _ = parse_cell(cell)
    assert v == pytest.approx(value, rel=1e-12) and d == decimals


def test_parse_cell_decimal_comma_second_number():
    assert parse_cell("12,5 (3,1)") == (12.5, 1, 3.1, 1)


@pytest.mark.parametrize("xml, value", [
    ("<td>12.3<sup>1</sup></td>", 12.3), ("<td>45<xref><sup>2</sup></xref></td>", 45.0),
    ("<td>3.4 × 10<sup>−5</sup></td>", 3.4e-05), ("<td>12.3<sup>a</sup></td>", 12.3),
])
def test_superscripts_are_not_glued_to_the_number(xml, value):
    assert parse_cell(_cell_text(ET.fromstring(xml)))[0] == pytest.approx(value, rel=1e-12)


# ---------------------------------------------------------------- spreadsheet text
def test_cell_float_text_forms():
    f = tabular._cell_float
    assert f("−0.5") == -0.5 and f("45%") == 45.0 and f("0,85") == 0.85 and f("1,234.5") == 1234.5
    assert f("1,234") == 1234.0 and f("1,234", dec_comma=True) == 1.234
    assert np.isnan(f("1_000")) and np.isnan(f("1,2,3")) and np.isnan(f("abc"))


def _one_column(path: Path) -> np.ndarray:
    seqs = [s for s in tabular.extract(path, raise_errors=True) if np.allclose(s.values, VALUES)]
    assert len(seqs) == 1, [s.values[:3] for s in tabular.extract(path)]
    return seqs[0].values


def test_semicolon_csv_with_decimal_commas(tmp_path):
    p = tmp_path / "semi.csv"
    p.write_text("id;x;y\n" + "\n".join(f"{i};{v:.3f};{2 * v:.2f}".replace(".", ",") for i, v in enumerate(VALUES)) + "\n")
    _one_column(p)
    assert len(tabular.extract(p)) == 2                    # x and y; `id` is monotone


def test_unicode_minus_column_keeps_its_negatives(tmp_path):
    p = tmp_path / "minus.csv"
    p.write_text("x\n" + "\n".join(f"{v:.3f}".replace("-", "−") for v in VALUES) + "\n", encoding="utf-8")
    assert (_one_column(p) < 0).sum() == (VALUES < 0).sum()


@pytest.mark.parametrize("encoding, lead", [("utf-16", ""), ("utf-16-le", "\t")])
def test_utf16_text_is_read(tmp_path, encoding, lead):
    p = tmp_path / "u16.txt"
    p.write_bytes((f"{lead}x\ty\n" + "\n".join(f"{lead}{v:.3f}\t{i}" for i, v in enumerate(VALUES)) + "\n").encode(encoding))
    assert tabular._sniff(p) == "text"
    _one_column(p)


def test_text_file_is_read_only_up_to_max_rows(tmp_path, monkeypatch):
    p = tmp_path / "big.csv"
    p.write_text("a,b\n" + "\n".join(f"{i},{v}" for i, v in enumerate(np.random.default_rng(2).normal(size=50_000))))
    seen = []
    real = tabular._decode
    monkeypatch.setattr(tabular, "_decode", lambda raw: (seen.append(len(raw)), real(raw))[1])
    (s,) = tabular.extract(p, max_rows=1000)
    assert len(s) == 999 and seen[0] < 0.05 * p.stat().st_size


def test_wide_matrix_is_fast(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    pytest.importorskip("h5py")
    p = tmp_path / "wide.mat"
    scipy_io.savemat(p, {"m": np.random.default_rng(3).normal(size=(2, 20000))})
    t0 = time.time()
    assert len(tabular.extract(p, raise_errors=True)) == 2          # the two rows; no column has 8 values
    assert time.time() - t0 < 10


def test_docx_merged_cells_are_read_once(tmp_path):
    docx = pytest.importorskip("docx")
    from rngdetect.sources import docx_tables
    d = docx.Document()
    t = d.add_table(rows=3, cols=2)
    for i in range(3):
        t.cell(i, 0).text, t.cell(i, 1).text = f"{i}.5", f"{i}.25"
    t.cell(0, 0).merge(t.cell(2, 0))
    d.save(tmp_path / "m.docx")
    (g,) = docx_tables.grids(tmp_path / "m.docx")
    assert [r[0] != "" for r in g.cells] == [True, False, False]
    assert [r[1] for r in g.cells] == ["0.25", "1.25", "2.25"]


def test_svg_with_odd_attributes_does_not_raise(tmp_path):
    from rngdetect.sources import svg
    assert svg._length("3.7px") == 3.7 and svg._length(None) == 0.0 and svg._length("abc") == 0.0
    assert svg.parse_transform("translate()") == (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    p = tmp_path / "a.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><defs>'
                 '<circle id="m" r="2"/></defs>' + "".join(
                     f'<use xlink:href="#m" x="{10 + 3 * i}.5px" y="{20 + (7 * i) % 13}px" transform="translate()"/>'
                     for i in range(12)) + "</svg>")
    svg.extract(p)


def test_gif_is_read_and_huge_images_are_skipped(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    from rngdetect.sources import raster
    img = np.full((120, 160, 3), 255, np.uint8)
    Image.fromarray(img).save(tmp_path / "a.gif")
    got = []
    monkeypatch.setattr(raster, "extract_array", lambda a, *r, **k: (got.append(a.shape), [])[1])
    raster.extract(tmp_path / "a.gif")
    assert got == [(120, 160, 3)]
    monkeypatch.setattr(raster, "MAX_IMAGE_PIXELS", 1000)
    raster.SKIPPED.clear()
    assert raster.extract(tmp_path / "a.gif") == [] and raster.SKIPPED[-1][1] == "too_many_pixels" and len(got) == 1


# ---------------------------------------------------------------- screen
def test_timeout_is_not_an_exception():
    assert not issubclass(screen._Timeout, Exception)


def test_timeout_keeps_earlier_hits(tmp_path, small_index_dir, monkeypatch):
    p = tmp_path / "x.csv"
    v = np.asarray(generate(SPEC_BY_NAME["numpy_legacy:normal:even"], 42, 200))[100:160]
    p.write_text("x\n" + "\n".join(repr(float(a)) for a in 3 + 2 * v) + "\n")

    def late_timeout(*a, **k):
        raise screen._Timeout()
    monkeypatch.setattr(screen, "match_trend_many", late_timeout)
    monkeypatch.setattr(screen, "_INDEX", None)
    res = screen.screen_file(p, small_index_dir)
    assert "timeout" in res["error"] and res["hits"] and res["hits"][0]["seed"] == 42


def test_index_cache_follows_the_requested_directory(tmp_path, small_index_dir, monkeypatch):
    other = tmp_path / "idx2"
    specs = [SPEC_BY_NAME["numpy_legacy:normal:even"]]
    build_index(other, seeds=[1, 2], raw_length=2000, fp_length=2000, jobs=1, specs=specs, log=lambda *a: None)
    monkeypatch.setattr(screen, "_INDEX", None)
    assert screen._index(small_index_dir).n_streams > 2
    assert screen._index(other).n_streams == 2
    assert screen._index(None).n_streams == 2                      # no path: whatever is loaded


def test_screen_paths_restores_the_margin(tmp_path, small_index_dir):
    from rngdetect.match import evidence
    before = evidence.MARGIN_BITS
    screen.screen_paths([], tmp_path / "out", jobs=1, index_dir=small_index_dir, nice=0, margin=33.0, log=lambda *a: None)
    assert evidence.MARGIN_BITS == before


def test_native_order_free_hit_does_not_stop_later_passes(small_index_dir, monkeypatch):
    """An order-free native hit is kept, but the sequence still reaches the trend pass."""
    index = StreamIndex(small_index_dir)
    u = np.asarray(generate(SPEC_BY_NAME["stata_mt64:uniform"], 20, 400))[300:360]
    vals = np.random.default_rng(5).permutation(np.round(10 + 5 * u, 4))
    s = Sequence(vals, True, Provenance("tabular", "study.dta", "", "score", "column"), 0.00005, "data")
    seen = []
    monkeypatch.setattr(screen, "match_trend_many", lambda seqs, *a, **k: (seen.extend(seqs), [])[1])
    hits = screen.screen_sequences([s], index)
    assert [h.extra.get("native_tier") for h in hits] == [".dta"] and hits[0].kind == "sorted"
    assert len(seen) == 1


def test_paired_with_no_streams_returns_nothing(small_index_dir):
    from rngdetect.match.paired import match_paired
    r = np.random.default_rng(0)
    assert match_paired(r.normal(size=30), r.normal(size=30), 0.01, StreamIndex(small_index_dir),
                        np.empty(0, dtype=np.int64)) == []


def test_build_skips_a_generator_with_no_seed_in_range(tmp_path):
    specs = [SPEC_BY_NAME["numpy_legacy:normal:even"], next(s for n, s in SPEC_BY_NAME.items() if n.startswith("atp_win"))]
    build_index(tmp_path, seeds=[2 ** 24 + 5], raw_length=2000, fp_length=2000, jobs=1, specs=specs, log=lambda *a: None)
    assert StreamIndex(tmp_path).n_streams == 1


def test_npy_is_not_listed_as_a_native_type():
    from rngdetect.sources import registry
    assert set(config.NATIVE_GENERATORS) <= registry.SUPPORTED


# ---------------------------------------------------------------- report and scripts
def test_replay_outline_notes_skips_and_variants():
    from rngdetect.report.replay import replay_script
    base = {"seed": 7, "loc": 1.0, "scale": -2.0, "a": 0, "b": 1, "n": 10, "offset": 500, "locator": "", "family": "f",
            "axis": "column", "scope": "family", "obs_start": 0, "obs_end": 10, "tier": 1, "max_abs_resid": 0.0}
    out = replay_script([{**base, "generator": "python_random:normal:normalvariate"}])
    assert "random.normalvariate(" in out and "500 draw(s) of this stream consumed before this block" in out
    assert "mirror image" in out
    odd = next(n for n in SPEC_BY_NAME if n.startswith("numpy_legacy:normal") and n.endswith(":odd"))
    assert "one uniform draw" in replay_script([{**base, "generator": odd, "scale": 2.0}])


def _load_script(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_auto_export_isolates_a_failing_article(tmp_path, monkeypatch):
    ae = _load_script("auto_export")

    def fake_export(ids, a):
        if "PMC2" in ids:
            raise RuntimeError("bad article")
        return {"papers": [{"pmcid": p} for p in ids], "n_findings": len(ids), "pushed": {"runs": len(ids)}}
    monkeypatch.setattr(ae, "export", fake_export)
    monkeypatch.setattr(ae, "log", lambda m: None)
    rep, failed = ae.export_each(["PMC1", "PMC2", "PMC3"], None)
    assert [p["pmcid"] for p in rep["papers"]] == ["PMC1", "PMC3"] and rep["pushed"] == {"runs": 2}
    assert list(failed) == ["PMC2"] and "bad article" in failed["PMC2"]
    ae.save_state(tmp_path / "s.json", {"exported": {}})
    assert (tmp_path / "s.json").read_text().startswith("{") and not (tmp_path / "s.json.tmp").exists()
