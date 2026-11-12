"""MATLAB export reader and checker, on a synthetic export (no MATLAB needed)."""

import numpy as np
import pytest

from rngdetect.generators import SPEC_BY_NAME, STREAM_SPECS, generate_many, matlab
from rngdetect.report import replay, workbench

SEEDS = [0, 1, 2, 42, 5489, 2**32 - 1]
L = 64
IMAX = [2, 7]
RL = 12
PN = [5, 9]


def _u(seed, n):
    return np.random.RandomState(matlab._mt_seed(seed)).random_sample(n)


@pytest.fixture
def export(tmp_path, monkeypatch):
    d = tmp_path / "matlab_export"
    d.mkdir()
    (d / "seeds.txt").write_text("\n".join(map(str, SEEDS)))
    rows = {name: np.random.default_rng(i).standard_normal((len(SEEDS), L))
            for i, name in enumerate(matlab.EXPORT_FILES.values())}
    rows["legacy_v4uniform.bin"][-1] = np.nan          # MATLAB rejected 2^32-1 for rand('seed',.)
    for name, a in rows.items():
        a.astype("<f8").tofile(d / name)
    nc = len(SEEDS)
    np.stack([_u(s, 16) for s in SEEDS]).astype("<f8").tofile(d / "rand_check.bin")
    # randi/randperm built to the hypotheses the checker tests, so every line reads "equals"
    np.stack([np.concatenate([np.ceil(m * _u(s, RL)) for m in IMAX]) for s in SEEDS]).astype("<u2").tofile(d / "randi.bin")
    np.stack([np.concatenate([np.argsort(_u(s, n), kind="stable") + 1 for n in PN]) for s in SEEDS]).astype("<u2").tofile(d / "randperm.bin")
    cons = [[_u(s, 40)[j:j + 4] for m in IMAX for j in (1, 2, 3)] + [_u(s, 40)[n:n + 4] for n in PN] for s in SEEDS]
    np.asarray(cons).astype("<f8").tofile(d / "consumption.bin")
    (d / "manifest.txt").write_text(
        f"release=test\nn_seeds={len(SEEDS)}\nrandn_length={L}\nn_check={nc}\n"
        f"randi_imax={' '.join(map(str, IMAX))}\nrandi_length={RL}\nrandperm_n={' '.join(map(str, PN))}\n"
        f"legacy_length={L}\nlegacy_v5uniform_valid=6\nlegacy_v5normal_valid=6\n"
        f"legacy_v4uniform_valid=5\nlegacy_v4uniform_first_error=bad seed\nlegacy_v4normal_valid=6\n")
    monkeypatch.setenv("RNGDETECT_MATLAB_EXPORT", str(d))
    return d, rows


def test_streams_read_from_their_files(export):
    _, rows = export
    for (gen, fam), name in matlab.EXPORT_FILES.items():
        spec = next(s for s in STREAM_SPECS if s.generator == gen and s.family == fam)
        got = generate_many(spec, [42, 1], 32)
        assert np.array_equal(got, rows[name][[3, 1], :32])


def test_rejected_legacy_seeds_are_not_indexed(export):
    spec = SPEC_BY_NAME["matlab_v4:uniform"]
    assert spec.index_seeds(SEEDS) == SEEDS[:-1]
    assert SPEC_BY_NAME["matlab_v4:normal"].index_seeds(SEEDS) == SEEDS
    generate_many(spec, spec.index_seeds(SEEDS), L)               # no NaN error
    with pytest.raises(RuntimeError):
        generate_many(spec, SEEDS, L)


def test_without_export_legacy_specs_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("RNGDETECT_MATLAB_EXPORT", str(tmp_path / "none"))
    spec = SPEC_BY_NAME["matlab_v5:uniform"]
    assert spec.index_seeds(SEEDS) == SEEDS
    with pytest.raises(RuntimeError):                             # build_index catches this and skips
        generate_many(spec, SEEDS, L)


def test_snippets_and_report_tables_cover_matlab_generators():
    for spec in STREAM_SPECS:
        if spec.generator.startswith("matlab"):
            assert spec.snippet(7)
            assert spec.generator in replay._PRELUDE and spec.generator in workbench._GEN_PHRASE
            assert (spec.generator, spec.family) in replay._CALL
    assert "R2006b" in SPEC_BY_NAME["matlab_v5:normal"].snippet(0)
    assert "rand('seed',3)" in SPEC_BY_NAME["matlab_v4:uniform"].snippet(3)


def test_check_export_report(export):
    d, _ = export
    rep = "\n".join(matlab.check_export(d))
    assert "rand: matches numpy_legacy:uniform" in rep
    assert "randi(7): equals ceil(7*rand)" in rep
    assert "randperm(9): equals the sort order" in rep
    assert "after randi(2,1,1): rand offset 1" in rep
    assert "after randperm(5): rand offset 5" in rep
    assert "legacy v4uniform: 5 of 6 seeds accepted (first error: bad seed)" in rep


def test_check_export_fails_on_rand_mismatch(export):
    d, _ = export
    np.zeros((len(SEEDS), 16)).astype("<f8").tofile(d / "rand_check.bin")
    with pytest.raises(RuntimeError):
        matlab.check_export(d)
