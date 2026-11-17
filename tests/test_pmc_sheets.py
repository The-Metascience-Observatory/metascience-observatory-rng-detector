"""Supplementary-spreadsheet screen over a fake PMC OA mirror shard."""

import json

import numpy as np
import pandas as pd
import pytest

from rngdetect.match import evidence, gpu


@pytest.fixture(autouse=True)
def _reset_margin():
    yield
    evidence.set_margin(10.0)


def _mirror(root):
    """PMC12/PMC1234/ with three articles: a seeded xlsx column, a seeded csv column, real-looking data."""
    sd = root / "PMC12" / "PMC1234"
    a1, a2, a3 = (sd / f"PMC1234000{i}.1" for i in (1, 2, 3))
    for a in (a1, a2, a3):
        a.mkdir(parents=True)
        (a / f"{a.name}.metadata.json").write_text("{}")
    np.random.seed(7)
    fine = np.random.normal(50, 10, 40)
    pd.DataFrame({"id": range(40), "score": np.round(fine, 6), "group": ["a", "b"] * 20}) \
        .to_excel(a1 / "supp_data.xlsx", index=False, sheet_name="Raw")
    np.random.seed(42)
    vals = np.random.normal(120, 15, 40)
    pd.DataFrame({"id": range(40), "sbp": np.round(vals, 6)}).to_csv(a2 / "table_s1.csv", index=False)
    rng = np.random.default_rng(99)
    pd.DataFrame({"x": np.round(rng.normal(5, 1, 40), 6)}).to_csv(a3 / "real.csv", index=False)
    (a3 / "broken.xlsx").write_bytes(b"PK\x03\x04 not really a workbook")
    (a2 / ".part-abc.xlsx").write_bytes(b"partial")
    (a2 / "notes.part-123.csv").write_text("1,2,3\n")
    (sd / "_manifest.tsv").write_text("key\tsize\n")
    return sd


def test_sheet_files_skip_partials(tmp_path):
    from rngdetect.corpus.pmc_sheets import sheet_files
    sd = _mirror(tmp_path / "m")
    names = [f.name for f in sheet_files(sd / "PMC12340002.1")]
    assert names == ["table_s1.csv"]


def test_list_units_with_pmcid_list(tmp_path):
    from rngdetect.corpus.pmc_sheets import list_units
    _mirror(tmp_path / "m")
    units = list_units(tmp_path / "m", {"PMC12340002", "PMC12340003.1", "PMC99990001"})
    assert len(units) == 1 and [a.name for a in units[0][1]] == ["PMC12340002.1", "PMC12340003.1"]
    assert len(list_units(tmp_path / "m")[0][1]) == 3


def test_runner_finds_seeded_sheet_columns(small_index_dir, tmp_path):
    from rngdetect.corpus.pmc_sheets import run
    _mirror(tmp_path / "m")
    use_gpu = gpu.available()
    tot = run(tmp_path / "out", tmp_path / "m", jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu,
              nice=0, log=lambda *a: None)
    assert tot["articles"] == 3 and tot["errors"] == 0
    out = tmp_path / "out/sheets"
    hits = [json.loads(l) for l in (out / "PMC12_PMC1234.jsonl").read_text().splitlines()]
    found = {(h["context"]["pmcid"], h["context"]["file"], h["seed"]) for h in hits}
    assert ("PMC12340001", "supp_data.xlsx", 7) in found
    assert ("PMC12340002", "table_s1.csv", 42) in found
    assert not any(h["context"]["pmcid"] == "PMC12340003" for h in hits)
    xl = next(h for h in hits if h["context"]["file"] == "supp_data.xlsx")
    assert xl["context"]["sheet"] == "Raw"
    st = json.loads((out / "PMC12_PMC1234.stats.json").read_text())
    assert st["files"] == 4 and st["file_errors"] == 1 and "broken.xlsx" in st["errors"][0]
    assert (out / "PMC12_PMC1234.done").exists()
    tot2 = run(tmp_path / "out", tmp_path / "m", jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu,
               nice=0, log=lambda *a: None)
    assert tot2["shards"] == 0


def test_isolated_extract_survives_crash_and_hang(tmp_path, monkeypatch):
    import os
    import signal
    import time
    from rngdetect.corpus.pmc_sheets import extract_isolated
    from rngdetect.sources import tabular
    sd = _mirror(tmp_path / "m")
    f = sd / "PMC12340002.1" / "table_s1.csv"
    seqs, err = extract_isolated(f, 1000, 30)
    assert err is None and any(len(s) == 40 for s in seqs)
    monkeypatch.setattr(tabular, "extract", lambda *a, **k: os.kill(os.getpid(), signal.SIGSEGV))
    assert extract_isolated(f, 1000, 30) == ([], "crash: signal 11")
    monkeypatch.setattr(tabular, "extract", lambda *a, **k: time.sleep(60))
    t0 = time.time()
    assert extract_isolated(f, 1000, 2) == ([], "timeout") and time.time() - t0 < 10


def test_prepare_with_no_usable_window_returns_none():
    from rngdetect.index.gpu_lookup import prepare
    assert prepare(np.array([1.0, 2.0, 1.5, 3.0, 2.5, 4.0] * 5), float("inf")) is None


def test_reader_sniffs_mislabelled_files(tmp_path):
    """Tab text and HTML saved as .xls, and cp1252 csv, are read by content, not by name."""
    import numpy as np
    from rngdetect.sources import tabular
    vals = np.random.RandomState(3).normal(10, 2, 40).round(4)
    body = "title line\n" + "id\tvalue\n" + "".join(f"r{i}\t{v}\n" for i, v in enumerate(vals))
    (tmp_path / "a.xls").write_text(body)
    html = "<html><body><table>" + "".join(f"<tr><td>{v}</td></tr>" for v in vals) + "</table></body></html>"
    (tmp_path / "b.xls").write_text(html)
    (tmp_path / "c.csv").write_bytes(("caf\xe9 \xb5g;x\n".encode("cp1252")) + "".join(f"{v};1\n" for v in vals).encode())
    for name in ("a.xls", "b.xls", "c.csv"):
        seqs = tabular.extract(tmp_path / name, raise_errors=True)
        assert any(np.allclose(s.values, vals) for s in seqs), name


def test_gpu_fault_stops_for_restart_then_falls_back_to_cpu(small_index_dir, tmp_path, monkeypatch):
    """A CUDA fault poisons the context: the run stops with GpuFault leaving the unit unfinished; after
    GPU_FAULT_LIMIT faults the unit is screened without the GPU and flagged."""
    from rngdetect.corpus import europepmc
    from rngdetect.corpus.pmc_sheets import run
    from rngdetect.index import gpu_lookup
    from rngdetect.match import gpu_fused

    class AcceleratorError(RuntimeError):
        pass

    def boom(*a, **k):
        raise AcceleratorError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(gpu_lookup, "GpuFingerprints", lambda index: object())
    monkeypatch.setattr(gpu_fused, "FusedCorrelation", lambda index: object())
    monkeypatch.setattr(europepmc, "gpu_candidates", boom)
    _mirror(tmp_path / "m")
    out = tmp_path / "out/sheets"
    kw = dict(jobs=1, index_dir=small_index_dir, margin=10.0, gpu=True, nice=0, log=lambda *a: None)
    for n in range(1, europepmc.GPU_FAULT_LIMIT + 1):
        with pytest.raises(europepmc.GpuFault):
            run(tmp_path / "out", tmp_path / "m", **kw)
        assert (out / "PMC12_PMC1234.gpu_faults").read_text() == str(n)
        assert not (out / "PMC12_PMC1234.done").exists()
    tot = run(tmp_path / "out", tmp_path / "m", **kw)
    assert tot["shards"] == 1 and tot["errors"] == 0
    assert (out / "PMC12_PMC1234.done").exists()
    st = json.loads((out / "PMC12_PMC1234.stats.json").read_text())
    assert "GPU faulted 2x" in st["coarse_scan_skipped"]
    hits = [json.loads(l) for l in (out / "PMC12_PMC1234.jsonl").read_text().splitlines()]
    assert {h["seed"] for h in hits} >= {7, 42}          # the CPU fingerprint lookup still finds them


def test_unit_value_budget_and_long_columns_are_capped(small_index_dir, tmp_path, monkeypatch):
    """Big units are cut to a value budget (columns first) and long columns to their first values;
    both are counted in the unit's stats."""
    from rngdetect.corpus import pmc_sheets as P
    from rngdetect.corpus.europepmc import _init
    _init(str(small_index_dir), 10.0, 0)
    art = tmp_path / "PMC1" / "PMC1234" / "PMC1234567.1"
    art.mkdir(parents=True)
    rng = np.random.default_rng(0)
    m = np.round(rng.normal(0, 1, (300, 4)), 4)
    (art / "big.csv").write_text("a,b,c,d\n" + "\n".join(",".join(map(str, r)) for r in m) + "\n")
    monkeypatch.setattr(P, "SEQ_MAX_VALUES", 100)
    monkeypatch.setattr(P, "UNIT_VALUES_MAX", 250)
    res = P.parse_sheet_shard(("u", [str(art)], P.MAX_ROWS, 60))
    st = res["stats"]
    assert st["seqs_truncated"] >= 2 and st["values_skipped_budget"] >= 100
    assert all(len(s[1]) <= 100 for s in res["seqs"]) and sum(len(s[1]) for s in res["seqs"]) <= 250
