"""JATS table adapter, corpus margin, fused GPU correlation and the Europe PMC runner."""

import gzip
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rngdetect.index.lookup import StreamIndex
from rngdetect.match import evidence, gpu
from rngdetect.match.ordered import clip_mask, match_ordered, scan_correlation
from rngdetect.sources.jats_tables import extract_article, parse_cell, tables
from rngdetect.sources.model import Provenance, Sequence


@pytest.fixture(autouse=True)
def _reset_margin():
    yield
    evidence.set_margin(10.0)


@pytest.mark.parametrize("cell,expect", [
    ("12.3 ± 4.5", (12.3, 1, 4.5, 1)),
    ("0.85 (0.80–0.90)", (0.85, 2, 0.80, 2)),
    ("23 (45%)", (23.0, 0, 45.0, 0)),
    ("−1.25", (-1.25, 2, None, 0)),
    ("1,234.5", (1234.5, 1, None, 0)),
    ("5 mg", (5.0, 0, None, 0)),
])
def test_parse_cell_numbers(cell, expect):
    v, d, v2, d2 = parse_cell(cell)
    assert (v, d) == expect[:2]
    if expect[2] is None:
        assert np.isnan(v2)
    else:
        assert (v2, d2) == expect[2:]


@pytest.mark.parametrize("cell", ["<0.001", "≥ 5", "12–15", "3 patients", "NA", "", "male"])
def test_parse_cell_non_numbers(cell):
    assert np.isnan(parse_cell(cell)[0])


def _article(pmcid, table_xml, extra=""):
    return (f'<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>'
            f'<article-id pub-id-type="pmcid">{pmcid}</article-id>'
            f'<article-id pub-id-type="pmcid-ver">{pmcid}.1</article-id>'
            f'<pub-date><year>2021</year></pub-date></article-meta></front><body>{table_xml}{extra}</body></article>')


def _table(header, rows, label="Table 1"):
    th = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<table-wrap id="t1"><label>{label}</label><caption><p>Patients</p></caption>'
            f'<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></table-wrap>')


def test_spans_keep_columns_aligned():
    xml = ('<article><body><table-wrap id="t"><table><thead><tr><th rowspan="2">Group</th>'
           '<th colspan="2">Score</th></tr><tr><th>pre</th><th>post</th></tr></thead><tbody>'
           '<tr><td rowspan="2">A</td><td>1.1</td><td>2.2</td></tr><tr><td>1.3</td><td>2.4</td></tr>'
           '</tbody></table></table-wrap></body></article>')
    g = tables(ET.fromstring(xml))[0]
    assert g.cells == [["Group", "Score", ""], ["Group", "pre", "post"], ["A", "1.1", "2.2"], ["A", "1.3", "2.4"]]
    assert g.header_rows == 2


def test_seeded_column_and_second_numbers_extracted():
    np.random.seed(42)
    vals = np.random.normal(120, 15, 30)
    sds = np.random.uniform(5, 9, 30)
    rows = [[f"P{i + 1}", f"{v:.2f}", f"{v:.1f} ± {s:.1f}", "yes"] for i, (v, s) in enumerate(zip(vals, sds))]
    art = ET.fromstring(_article("PMC123", _table(["ID", "SBP", "SBP mean ± SD", "Treated"], rows),
                                 '<supplementary-material><media xlink:href="data.xlsx"/></supplementary-material>'))
    r = extract_article(art, "shard0")
    assert (r.pmcid, r.pmcid_ver, r.year, r.n_tables) == ("PMC123", "PMC123.1", 2021, 1)
    by = {(s.provenance.family, s.provenance.extra["part"]): s for s in r.sequences}
    s = by[("SBP", "value")]
    assert np.allclose(s.values, np.round(vals, 2)) and s.precision == 0.005 and s.ordered
    assert s.provenance.extra["col"] == 2 and s.provenance.locator == "Table 1"
    assert ("SBP mean ± SD [2nd]", "second") in by
    assert r.links == [{"kind": "sheet", "href": "data.xlsx", "ext": ".xlsx"}]
    assert not any(k[0] == "ID" for k in by)          # text column


def test_margin_is_read_at_call_time(small_index_dir):
    ix = StreamIndex(small_index_dir)
    np.random.seed(42)
    col = np.random.normal(0, 1, 40)
    s = Sequence(col, True, Provenance("test", "f", "", "fam", "y"), 1e-9)
    assert match_ordered(s, ix)
    evidence.set_margin(1e6)
    assert match_ordered(s, ix) == []


def _write_shard(path, articles):
    with gzip.open(path, "wt") as f:
        f.write("<articles>" + "".join(articles) + "</articles>")


def _shard_articles():
    np.random.seed(7)
    fine = np.random.normal(50, 10, 40)                  # 6 decimals: fingerprint stage
    np.random.seed(42)
    coarse = np.random.normal(0.85, 0.05, 30)            # 2 decimals: correlation scan (GPU)
    rng = np.random.default_rng(99)
    real = rng.normal(5, 1, 30)
    a1 = _article("PMC1", _table(["id", "x"], [[i, f"{v:.6f}"] for i, v in enumerate(fine)]))
    a2 = _article("PMC2", _table(["id", "y"], [[i, f"{v:.2f}"] for i, v in enumerate(coarse)]))
    a3 = _article("PMC3", _table(["id", "z"], [[i, f"{v:.2f}"] for i, v in enumerate(real)]))
    return [a1, a2, a3]


def test_runner_finds_seeded_columns(small_index_dir, tmp_path):
    from rngdetect.corpus.europepmc import run
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_shard(corpus / "PMC1_PMC3.xml.gz", _shard_articles())
    use_gpu = gpu.available()
    tot = run(tmp_path / "out", corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu, nice=0,
              log=lambda *a: None)
    assert tot["articles"] == 3 and tot["errors"] == 0
    hits = [json.loads(l) for l in (tmp_path / "out/tables/PMC1_PMC3.jsonl").read_text().splitlines()]
    found = {(h["context"]["pmcid"], h["seed"]) for h in hits}
    assert ("PMC1", 7) in found
    if use_gpu:
        assert ("PMC2", 42) in found
    assert not any(h["context"]["pmcid"] == "PMC3" for h in hits)
    assert (tmp_path / "out/tables/PMC1_PMC3.done").exists()
    man = (tmp_path / "out/manifest/PMC1_PMC3.jsonl").read_text().splitlines()
    assert len(man) == 3
    # resumable: a second run skips the finished shard
    tot2 = run(tmp_path / "out", corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu, nice=0,
               log=lambda *a: None)
    assert tot2["shards"] == 0


@pytest.mark.skipif(not gpu.available(), reason="no CUDA")
def test_fused_correlation_matches_cpu_scan(small_index_dir):
    from rngdetect.match.evidence import search_bits
    from rngdetect.match.gpu_fused import FusedCorrelation
    from rngdetect.match.ordered import _dedupe, verify_candidate
    ix = StreamIndex(small_index_dir)
    F = FusedCorrelation(ix, cap=1 << 16)
    ids = np.arange(ix.n_streams)
    rng = np.random.default_rng(5)
    cols = []
    for seed, n, d in [(42, 30, 2), (3, 20, 1), (123, 50, 2)]:
        np.random.seed(seed)
        np.random.normal(size=int(rng.integers(0, 3000)) * 2)
        cols.append(np.round(np.random.normal(10, 2, n), d))
    noise = np.random.default_rng(31337)            # seed outside the test index
    cols += [np.round(noise.normal(10, 2, 30), 2) for _ in range(5)]
    precs = [0.005, 0.05, 0.005] + [0.005] * 5
    preps = [F.prepare(c, p, clip_mask) for c, p in zip(cols, precs)]
    search = search_bits(ix.n_streams, ix.raw_length, 1)
    for k, (c, p, cands) in enumerate(zip(cols, precs, F.scan(preps))):
        g = _dedupe([b for _, sid, off in cands for b in verify_candidate(c, p, ix.stream(sid), off, sid, search)])
        cpu = scan_correlation(Sequence(c, True, Provenance("t", "f", "", "c", "y"), p), ix, ids)
        assert [(b.obs_start, b.obs_end, b.stream_id, b.offset) for b in g] == \
            [(b.obs_start, b.obs_end, b.stream_id, b.offset) for b in cpu]
        assert bool(g) == (k < 3)
    assert all(len(x) == 0 for x in [_dedupe([b for _, sid, off in cands
                                              for b in verify_candidate(c, 0.005, ix.stream(sid), off, sid, search)])
                                      for c, cands in zip(cols[3:], F.scan(preps[3:]))])


@pytest.mark.skipif(not gpu.available(), reason="no CUDA")
def test_fused_correlation_survives_candidate_overflow(small_index_dir):
    """Degenerate queries (few distinct values) match a large share of all windows and overflow the
    candidate buffer; the overflow path once wrote through wild addresses on the RTX 5090 and lost
    the CUDA context. The scan must finish, keep the context usable and still find the real column."""
    import torch
    from rngdetect.match.gpu_fused import FusedCorrelation
    ix = StreamIndex(small_index_dir)
    F = FusedCorrelation(ix, cap=256)
    np.random.seed(42)
    seeded = np.round(np.random.normal(10, 2, 30), 2)
    degenerate = [np.tile([1, 2, 3, 4, 5, 3, 2, 4], 2).astype(float) + k for k in range(40)]
    preps = [F.prepare(c, 0.5, clip_mask) for c in degenerate] + [F.prepare(seeded, 0.005, clip_mask)]
    assert all(p is not None for p in preps)
    seen = []
    kern = F.kern

    class Recording:                                # records the counter after every launch
        def __getitem__(self, grid):
            def launch(*a, **k):
                kern[grid](*a, **k)
                seen.append(int(F.counter.item()))
            return launch
    F.kern = Recording()
    for _ in range(3):
        out = F.scan(preps)
        torch.cuda.synchronize()
    assert max(seen) > F.cap                        # the overflow path really ran
    assert any(off == 0 for _, _, off in out[-1])
    assert all(0 <= sid < ix.n_streams for c in out for _, sid, _ in c)


@pytest.mark.parametrize("cell,expect", [
    ("â\u0088\u00921.25", (-1.25, 2)),                      # U+2212 minus, double-encoded
    ("12.3Â Â±Â 4.5", (12.3, 1)),   # NBSP ± NBSP, double-encoded
])
def test_parse_cell_repairs_double_encoding(cell, expect):
    v, d, v2, _ = parse_cell(cell)
    assert (v, d) == expect
    if "±" in cell:
        assert v2 == 4.5


def test_fix_text_leaves_clean_text():
    from rngdetect.sources.jats_tables import fix_text
    assert fix_text("café −1 μg") == "café −1 μg"
    assert fix_text("Î¼g/mL") == "μg/mL"
    assert np.isnan(parse_cell("12â\u0080\u009315")[0])         # en-dash range, double-encoded


def test_fix_text_repairs_text_encoded_wrong_twice():
    from rngdetect.sources.jats_tables import fix_text
    twice = "°".encode("utf-8").decode("latin-1").encode("utf-8").decode("latin-1")
    assert twice != "°" and fix_text(f"Angle ({twice})") == "Angle (°)"
    assert fix_text("DÃ­az") == "Díaz"
