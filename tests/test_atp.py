"""Analysis ToolPak Random Number Generation (rngdetect/generators/atp.py).

The rand() references are the C libraries' own: Microsoft's srand(1) gives 41, 18467, 6334,
26500, 19169, 15724 and Apple's gives 16807, 282475249, 1622650073 (and srand(12345) gives
u = 0.096616529, 0.833994627, printed by the C library on macOS). No value here was
produced by Excel: ATP_NORMAL_RECALLED is a ToolPak normal column quoted from memory, kept
as a regression value for the bisection, not as evidence.
"""

import numpy as np
from scipy.special import ndtri

from rngdetect.generators import SPEC_BY_NAME, STREAM_SPECS, atp, generate
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.report.replay import replay_script
from rngdetect.sources.model import Provenance, Sequence

ATP_NORMAL_RECALLED = {12517: -0.300232159, 3299: -1.277683168, 19545: 0.244257308}


def test_windows_rand_is_msvc():
    assert atp._rand_many("atp_win", [1], 6)[0].tolist() == [41, 18467, 6334, 26500, 19169, 15724]
    u = generate(SPEC_BY_NAME["atp_win:uniform"], 1, 3)
    assert [round(x, 9) for x in u] == [0.001251259, 0.563585314, 0.193304239]


def test_mac_rand_is_apple_libc():
    assert atp._rand_many("atp_mac", [1], 3)[0].tolist() == [16807, 282475249, 1622650073]
    u = generate(SPEC_BY_NAME["atp_mac:uniform"], 12345, 2)
    assert [round(x, 9) for x in u] == [0.096616529, 0.833994627]
    # srand(0): Apple's rand() replaces a zero state
    assert atp._rand_many("atp_mac", [0], 1)[0, 0] == 123459876 * 16807 % 0x7FFFFFFF


def test_bisection_normal():
    for k, z in ATP_NORMAL_RECALLED.items():
        assert round(float(atp.norminv(np.array([k / 32767]))[0]), 9) == z
    u = np.linspace(0.001, 0.999, 999)
    z = atp.norminv(u)
    assert np.abs(z - ndtri(u)).max() < 2e-4            # close to, but not, NORM.S.INV
    assert np.abs(z - ndtri(u)).max() > 1e-7
    assert np.all(np.modf(z * 2.0**40 / atp.BRACKET)[0] == 0)   # dyadic fractions of the bracket
    ends = atp.norminv(np.array([0.0, 1.0]))
    assert np.isfinite(ends).all() and ends[0] < -4 < 4 < ends[1]


def test_normal_stream_is_bisection_of_uniform():
    for mode in atp.MODES:
        u = generate(SPEC_BY_NAME[f"{mode}:uniform"], 7, 200)
        z = generate(SPEC_BY_NAME[f"{mode}:normal:bisect"], 7, 200)
        assert np.array_equal(z, atp.norminv(u))


def test_streams_and_seed_ranges():
    names = {s.name for s in STREAM_SPECS if s.generator.startswith("atp_")}
    assert names == {f"{m}:{f}" for m in atp.MODES for f in ("uniform", "normal:bisect")}
    assert SPEC_BY_NAME["atp_win:uniform"].index_seeds([1, 42, 32767, 32768, 123456]) == [1, 42, 32767]
    assert SPEC_BY_NAME["atp_mac:uniform"].index_seeds([1, 123456, 2**31 - 1]) == [1, 123456]


def test_toolpak_columns_found_with_replay(small_index_dir):
    ix = StreamIndex(small_index_dir)
    for name, vals in (
            ("atp_win:uniform", np.round(10 + 5 * generate(SPEC_BY_NAME["atp_win:uniform"], 42, 60), 3)),
            ("atp_mac:normal:bisect", np.round(100 + 15 * generate(SPEC_BY_NAME["atp_mac:normal:bisect"], 42, 60), 2))):
        seq = Sequence(vals, True, Provenance("tabular", "f.xlsx", "", "score", "column"),
                       0.0005 if "uniform" in name else 0.005, "data")
        blocks = match_ordered(seq, ix)
        assert blocks, name
        b = blocks[0]
        assert ix.spec(b.stream_id).name == name and ix.seed(b.stream_id) == 42
        assert "Random Seed 42" in SPEC_BY_NAME[name].snippet(42)
        h = dict(generator=name, seed=42, offset=0, n=60, loc=None, scale=None, a=10.0, b=5.0,
                 locator="", family="score", axis="column", scope="family", obs_start=0, obs_end=60,
                 tier=1, max_abs_resid=0.005, kind="ordered")
        assert "Random Seed 42" in replay_script([h])
