"""VBA Rnd / Randomize against values VBA itself prints.

FRESH and Rnd(-1) are the widely published VBA/VB6 values. RANDOMIZE_REF came from Wine's
VBScript runtime (a reimplementation tested against Windows; same Rnd as VBA), running
`Rnd -1: Randomize s: Print Rnd, Rnd, Rnd` with Single precision printed to 7 digits.
"""

import numpy as np
import pytest
from scipy.special import ndtri

from rngdetect.generators import SPEC_BY_NAME, STREAM_SPECS, generate, vba
from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.report.replay import replay_script
from rngdetect.sources.model import Provenance, Sequence

FRESH = [0.7055475, 0.533424, 0.5795186, 0.2895625, 0.301948,
         0.7747401, 0.01401764, 0.7607236, 0.81449, 0.7090379]
RANDOMIZE_REF = {
    0: [0.3328429, 0.3203611, 0.08723754],
    1: [0.3335753, 0.06816387, 0.5938293],
    2: [0.5828429, 0.5703611, 0.3372375],
    42: [0.9078093, 0.6110868, 0.1681854],
    12345: [0.376422, 0.8146238, 0.7294495],
    1234: [0.2792388, 0.3405485, 0.4485504],
    123456789: [0.6766692, 0.6170073, 0.2129242],
    2.5: [0.6451598, 0.1959105, 0.02308959],
    -7: [0.5190611, 0.4492064, 0.6382019],
}


def _seven(xs):
    return [float(f"{np.float32(x):.7g}") for x in xs]


def test_fresh_session_matches_vba():
    assert _seven(generate(SPEC_BY_NAME["vba_fresh:uniform"], 0, 10)) == FRESH


def test_rnd_minus_one():
    assert _seven([vba.rnd_negative_state(-1.0) / vba.MOD]) == [0.224007]


@pytest.mark.parametrize("seed", list(RANDOMIZE_REF))
def test_randomize_matches_vbscript(seed):
    x = vba.randomize(vba.rnd_negative_state(-1.0), seed)
    got = []
    for _ in range(3):
        x = vba._step(x)
        got.append(x / vba.MOD)
    assert _seven(got) == RANDOMIZE_REF[seed]
    if float(seed).is_integer() and seed >= 0:
        assert _seven(generate(SPEC_BY_NAME["vba_randomize:uniform"], int(seed), 3)) == RANDOMIZE_REF[seed]


def test_rnd_negative_seed_stream_starts_with_the_seeding_call():
    u = generate(SPEC_BY_NAME["vba_rnd_neg:uniform"], 1, 4)
    assert _seven(u[:1]) == [0.224007]                      # Rnd(-1) itself is draw 0
    assert u[1] == vba._step(vba.rnd_negative_state(-1.0)) / vba.MOD


def test_randomize_fresh_uses_the_start_up_state():
    x = vba.randomize(vba.FRESH_STATE, 42)
    assert generate(SPEC_BY_NAME["vba_randomize_fresh:uniform"], 42, 1)[0] == vba._step(x) / vba.MOD


def test_invnormal_is_ndtri_of_rnd():
    u = generate(SPEC_BY_NAME["vba_randomize:uniform"], 7, 50)
    assert np.array_equal(generate(SPEC_BY_NAME["vba_randomize:normal:invnormal"], 7, 50), ndtri(u))


def test_index_seeds():
    fresh = SPEC_BY_NAME["vba_fresh:uniform"]
    assert fresh.index_seeds(list(range(100))) == [0]
    neg = SPEC_BY_NAME["vba_rnd_neg:uniform"]
    assert 0 not in neg.index_seeds([0, 1, 2])
    # Randomize hashes the Double's high word into 16 bits: 1 and 1 + 2^-30 share it
    r = SPEC_BY_NAME["vba_randomize:uniform"]
    seeds = r.index_seeds(list(range(2000)))
    states = {vba.start_state("vba_randomize", s) for s in seeds}
    assert len(states) == len(seeds)


def test_all_eight_streams_registered():
    names = {s.name for s in STREAM_SPECS if s.generator.startswith("vba_")}
    assert names == {f"{m}:{f}" for m in vba.MODES for f in ("uniform", "normal:invnormal")}


def test_rnd_zero_becomes_nan_not_infinity():
    # Rnd = 0 recurs once per 2^24 draws; NORM.S.INV(0) is #NUM! in Excel. Find a stream
    # that hits it and check the normal stream carries NaN there, never -inf.
    from rngdetect import config
    from rngdetect.generators.seeds import default_seeds
    seeds = vba.index_seeds("vba_randomize_fresh", default_seeds())
    u = vba._uniform_many("vba_randomize_fresh", seeds, config.RAW_LENGTH)
    rows = np.nonzero((u == 0).any(axis=1))[0]
    assert len(rows)
    z = vba.generate_many("vba_randomize_fresh", "invnormal", [seeds[rows[0]]], config.RAW_LENGTH)[0]
    assert not np.isinf(z).any() and np.isnan(z).sum() == (u[rows[0]] == 0).sum()

def test_excel_macro_column_found_with_replay(small_index_dir):
    ix = StreamIndex(small_index_dir)
    u = generate(SPEC_BY_NAME["vba_randomize:uniform"], 42, 60)
    # Rnd -1: Randomize 42: Cells(i, 2) = Round(50 + 30 * Rnd, 2)
    vals = np.round(50 + 30 * u, 2)
    seq = Sequence(vals, True, Provenance("tabular", "f.xlsx", "", "score", "column"), 0.005, "data")
    blocks = match_ordered(seq, ix)
    assert blocks
    b = blocks[0]
    assert ix.spec(b.stream_id).name == "vba_randomize:uniform" and ix.seed(b.stream_id) == 42
    assert "Randomize 42" in SPEC_BY_NAME["vba_randomize:uniform"].snippet(42)
    h = dict(generator="vba_randomize:uniform", seed=42, offset=0, n=60, loc=None, scale=None, a=50.0, b=30.0,
             locator="", family="score", axis="column", scope="family", obs_start=0, obs_end=60, tier=1,
             max_abs_resid=0.005, kind="ordered")
    assert "Randomize 42" in replay_script([h])
