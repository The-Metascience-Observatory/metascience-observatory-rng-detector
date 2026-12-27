"""One spreadsheet column that is another plus, or times, generated noise (sources/column_pairs.py).

The cases: replicate columns equal to another column plus normal noise, and variables equal to another
variable times uniform draws. All columns here are made up."""

import numpy as np
import pandas as pd
import pytest

from rngdetect.report.replay_kit import _location_sheet
from rngdetect.report.workbench import _sheet_block_cells
from rngdetect.screen import screen_file
from rngdetect.sources import column_pairs as C, tabular

PLAIN = ("ordered",)
PAIRS = ("ordered", "column-pairs")


def spectrum(n, decimals=2):
    """A smooth curve with two dips and small measured wiggles, as in an absorption spectrum."""
    t = np.linspace(0, 1, n)
    wiggle = np.random.default_rng(987_654_321).normal(0, 0.3, n)
    return np.round(95 - 25 * np.exp(-((t - 0.3) / 0.05) ** 2) - 15 * np.exp(-((t - 0.7) / 0.1) ** 2) + wiggle, decimals)


def write(tmp_path, name="s.xlsx", **cols):
    f = tmp_path / name
    pd.DataFrame(cols).to_excel(f, index=False) if name.endswith("x") else pd.DataFrame(cols).to_csv(f, index=False)
    return f


def found(f, index_dir, matchers=PAIRS):
    res = screen_file(f, index_dir, matchers=matchers)
    assert res["error"] is None
    return res["hits"]


def test_replicates_are_a_real_column_plus_noise(tmp_path, small_index_dir):
    r1 = spectrum(200)
    np.random.seed(42)
    f = write(tmp_path, wavenumber=np.arange(200.0), R1=r1, R2=r1 + 0.5 * np.random.normal(size=200),
              R3=r1 + 0.5 * np.random.normal(size=200))
    assert found(f, small_index_dir, PLAIN) == []
    hits = {h["family"]: h for h in found(f, small_index_dir)}
    assert set(hits) == {"R2 minus R1", "R3 minus R1"}
    assert [(h["seed"], h["offset"], h["n"], h["axis"]) for h in hits.values()] == [(42, 0, 200, "column-pair"),
                                                                                 (42, 200, 200, "column-pair")]
    assert abs(abs(hits["R2 minus R1"]["b"]) - 0.5) < 1e-6
    assert hits["R2 minus R1"]["extra"]["column_pair"] == {"noisy": 3, "base": 2, "operation": "minus"}


def test_rounded_replicate(tmp_path, small_index_dir):
    r1 = spectrum(120)
    np.random.seed(42)
    f = write(tmp_path, R1=r1, R2=np.round(r1 + np.random.normal(0, 0.8, 120), 2))
    hits = found(f, small_index_dir)
    assert [(h["seed"], h["offset"], h["n"]) for h in hits] == [(42, 0, 120)]


def test_column_times_uniform(tmp_path, small_index_dir):
    total = np.round(np.exp(np.random.default_rng(987_654_321).normal(8, 1.2, 150)), 0)
    np.random.seed(123)
    f = write(tmp_path, "t.csv", total=total, part=total * np.random.uniform(0.20, 0.30, 150))
    assert found(f, small_index_dir, PLAIN) == []
    hits = found(f, small_index_dir)
    assert [(h["family"], h["seed"], h["offset"], h["n"]) for h in hits] == [("part over total", 123, 0, 150)]
    assert hits[0]["a"] == pytest.approx(0.20, abs=1e-5) and hits[0]["b"] == pytest.approx(0.10, abs=1e-5)


def test_base_may_be_the_right_hand_column(tmp_path, small_index_dir):
    base = np.round(np.exp(np.random.default_rng(987_654_321).normal(8, 1.2, 150)), 0)
    np.random.seed(42)
    f = write(tmp_path, "t.csv", y=base * (1 + 0.05 * np.random.normal(size=150)), base=base)
    assert [(h["family"], h["n"]) for h in found(f, small_index_dir)] == [("y over base", 150)]


def test_empty_rows_keep_the_cells_right(tmp_path, small_index_dir):
    r1 = spectrum(100)
    np.random.seed(42)
    r2 = r1 + 0.5 * np.random.normal(size=100)
    gap = np.full(3, np.nan)
    f = write(tmp_path, R1=np.concatenate([gap, r1]), R2=np.concatenate([gap, r2]))
    h, = found(f, small_index_dir)
    cells, exact = _sheet_block_cells(h, f)
    assert exact and cells[0] == (4, 1) and len(cells) == 100          # header, then three empty rows
    assert _location_sheet(h, f)[0]["location"].endswith("B5 - A5")


def test_a_generated_column_is_not_reported_again_as_a_pair(tmp_path, small_index_dir):
    np.random.seed(42)
    x = np.random.normal(100, 15, 100)
    f = write(tmp_path, dose=np.repeat([1.0, 2.0], 50), x=x, double=2 * x)
    assert {h["axis"] for h in found(f, small_index_dir)} == {"column"}


def test_copies_conversions_and_unrelated_columns_give_no_pair():
    rng = np.random.default_rng(5)
    a, b = rng.normal(10, 2, 300), rng.normal(10, 2, 300)
    num = np.column_stack([a, a + 3, a * 2.54, b])
    got = {(n, op, m) for n, op, m, *_ in C.sequences(num, [0, 1, 2, 3], tabular._decimals)}
    assert (0, "minus", 1) not in got and (1, "minus", 0) not in got          # constant difference
    assert (2, "over", 0) not in got and (0, "over", 2) not in got            # constant ratio
    assert not any({n, m} in ({0, 3}, {1, 3}) for n, _, m in got)             # unrelated


def test_pairs_of_wide_groups_stay_few():
    assert len(C.candidate_pairs(list(range(8)))) == 28
    assert len(C.candidate_pairs(list(range(1000)))) < 3000
    assert C.candidate_pairs([0, 1, 5, 6]) == [(0, 1), (5, 6)]                # a gap ends a group


def test_off_by_default_in_the_reader(tmp_path):
    r1 = spectrum(50)
    f = write(tmp_path, R1=r1, R2=r1 + np.random.default_rng(1).normal(0, 0.5, 50))
    assert {s.provenance.axis for s in tabular.extract(f)} == {"column"}
    assert C.AXIS in {s.provenance.axis for s in tabular.extract(f, column_pairs=True)}


def test_unrelated_seed_gives_nothing(tmp_path, small_index_dir):
    r1 = spectrum(300)
    noise = np.random.default_rng(987_654_322)
    f = write(tmp_path, R1=r1, R2=r1 + noise.normal(0, 0.5, 300), R3=r1 * (1 + noise.normal(0, 0.02, 300)))
    assert found(f, small_index_dir) == []


def test_a_pair_pays_for_the_extra_tries(tmp_path, small_index_dir):
    from rngdetect import config
    r1 = spectrum(100)
    np.random.seed(42)
    noise = 0.5 * np.random.normal(size=100)
    pair, = found(write(tmp_path, "p.csv", R1=r1, R2=r1 + noise), small_index_dir)
    plain, = found(write(tmp_path, "q.csv", d=np.round(noise, 10)), small_index_dir)
    assert plain["excess_bits"] - pair["excess_bits"] == pytest.approx(config.COLUMN_PAIR_EXTRA_BITS, abs=0.5)


def test_tex_table(small_index_dir):
    """A printed LaTeX table whose second column is the first plus two-decimal noise."""
    from rngdetect.index.lookup import StreamIndex
    from rngdetect.screen import screen_sequences
    from rngdetect.sources import registry, tex_tables
    base = spectrum(60)
    np.random.seed(42)
    y = np.round(base + np.random.normal(0, 0.8, 60), 2)
    body = " \\\\\n".join(f"{a:.2f} & {b:.2f}" for a, b in zip(base, y))
    tex = "\\begin{tabular}{cc}\nmeasured & predicted \\\\\n" + body + "\n\\end{tabular}"
    ix = StreamIndex(small_index_dir)
    assert not any(s.provenance.axis == C.AXIS for s in tex_tables.extract_text(tex, "a.tex")[0])
    registry.set_column_pairs(True)
    seqs, n = tex_tables.extract_text(tex, "a.tex")
    assert n == 1
    hits = screen_sequences(seqs, ix, matchers=("ordered",))
    assert [(h.family, h.seed, h.offset, h.n, h.tier) for h in hits] == [("predicted minus measured", 42, 0, 60, 1)]


def test_a_short_single_match_does_not_hide_the_pair():
    """Where the base is flat, base + noise matches on its own for a few rows; the pair explains them all."""
    def hit(cells, n, bits):
        return {"file": "f", "locator": "s", "generator": "g", "seed": 42, "offset": 0, "obs_start": 0, "obs_end": n,
                "n": n, "excess_bits": bits, "extra": {"cells": cells}}
    short, pair, full = hit("col 2", 30, 90.0), hit("col 2 minus col 1", 2000, 21000.0), hit("col 2", 2000, 21004.0)
    assert C.drop_explained([short, pair]) == [short, pair]
    assert C.drop_explained([full, pair]) == [full]
