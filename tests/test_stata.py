"""Stata mt64 and kiss32 streams against the reference values printed in Stata's manuals."""

import numpy as np
import pytest
from scipy.special import ndtri

from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.generators import stata
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.report.replay import replay_script
from rngdetect.sources.model import Provenance, Sequence

# [R] set seed (Stata 14+ and Stata 13 manuals), [FN] Random-number functions
MT64_REF = {123456789: [0.348871704556195, 0.266885709753138],
            472195: [0.713028143573182, 0.920524469911484],
            12345: [.3576297, .4004426, .6893833]}
KISS32_REF = {123456789: [0.136984078446403146, 0.643220667960122228],
              472195: [0.247166610788553953, 0.593119932804256678]}


@pytest.mark.parametrize("seed", list(MT64_REF))
def test_mt64_matches_stata_manual(seed):
    want = MT64_REF[seed]
    got = generate(SPEC_BY_NAME["stata_mt64:uniform"], seed, len(want))
    digits = 7 if seed == 12345 else 15
    assert got == pytest.approx(want, abs=0.6 * 10.0 ** -digits)


@pytest.mark.parametrize("seed", list(KISS32_REF))
def test_kiss32_matches_stata_manual(seed):
    got = generate(SPEC_BY_NAME["stata_kiss32:uniform"], seed, 2)
    assert got == pytest.approx(KISS32_REF[seed], abs=1e-17)


def test_mt64_vectorised_matches_scalar_reference_across_twists():
    # scalar MT19937-64 (Matsumoto & Nishimura reference code), first 700 outputs
    M = (1 << 64) - 1
    mt = [7] + [0] * 311
    for i in range(1, 312):
        mt[i] = (6364136223846793005 * (mt[i - 1] ^ (mt[i - 1] >> 62)) + i) & M
    out, idx = [], 312
    for _ in range(700):
        if idx >= 312:
            for i in range(312):
                x = (mt[i] & 0xFFFFFFFF80000000) | (mt[(i + 1) % 312] & 0x7FFFFFFF)
                mt[i] = mt[(i + 156) % 312] ^ (x >> 1) ^ (0xB5026F5AA96619E9 if x & 1 else 0)
            idx = 0
        x = mt[idx]; idx += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        x ^= x >> 43
        out.append(((x & M) >> 11) * 2.0 ** -53)
    assert np.array_equal(stata.mt64_uniform([7], 700)[0], out)


def test_invnormal_is_ndtri_of_runiform():
    u = generate(SPEC_BY_NAME["stata_kiss32:uniform"], 5, 50)
    assert np.array_equal(generate(SPEC_BY_NAME["stata_kiss32:normal:invnormal"], 5, 50), ndtri(u))


def test_rnormal_spec_needs_export(monkeypatch, tmp_path):
    monkeypatch.setenv("RNGDETECT_STATA_EXPORT", str(tmp_path))
    with pytest.raises(RuntimeError):
        generate(SPEC_BY_NAME["stata_mt64:normal"], 1, 10)


def test_stata_column_found_with_replay(small_index_dir):
    ix = StreamIndex(small_index_dir)
    u = stata.mt64_uniform([42], 60)[0]
    vals = np.round(120 + 15 * ndtri(u), 1)          # set seed 42; gen sbp = round(120+15*invnormal(runiform()), .1)
    seq = Sequence(vals, True, Provenance("tabular", "f.csv", "", "sbp", "column"), 0.05, "data")
    blocks = match_ordered(seq, ix)
    assert blocks
    b = blocks[0]
    assert ix.spec(b.stream_id).name == "stata_mt64:normal:invnormal" and ix.seed(b.stream_id) == 42
    assert "set seed 42" in SPEC_BY_NAME["stata_mt64:normal:invnormal"].snippet(42)
    h = dict(generator="stata_mt64:normal:invnormal", seed=42, offset=0, n=60, loc=120.0, scale=15.0, a=0, b=1,
             locator="", family="sbp", axis="column", scope="family", obs_start=0, obs_end=60, tier=1,
             max_abs_resid=0.05, kind="ordered")
    assert "invnormal(runiform())" in replay_script([h])
