"""Test the strided order search against planted data and an independent enumeration."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
try:
    from strided_probe import probe, verify, ordinal_index, _split_dense
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def opencl():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(str(exc))
    if not ctx.devices[0].double_fp_config:
        pytest.skip("double precision required")


def test_missing_neighbours_and_reordered_columns(opencl):
    z = np.random.RandomState(42).randn(9 + 8*60)[9:].reshape(-1, 8)
    rows = [
        np.round(6.2 - 0.9*z[:, 7], 1),
        np.round(np.exp(0.1 + 1.1*z[:, 0]), 2),
        np.exp(0.4 - 1.7*z[:, 3]),
        np.round(6.2 - 0.9*z[:, 7], 1),
    ]
    rows[-1][-1] += 0.5
    r = probe(rows, 39, 46, width=32, offsets=17, batch=3)
    assert len(r["candidates"]) == 4
    hits = list(verify(rows, r["candidates"]))
    assert sorted((h["row"], h["seed"], h["offset"], h["stride"], h["sign"], h["model"])
                  for h in hits) == [
        (0, 42, 16, 8, -1, "affine"),
        (1, 42, 9, 8, 1, "exp"),
        (2, 42, 12, 8, -1, "exp"),
    ]


def test_gpu_against_order_oracle(opencl):
    rng = np.random.default_rng(47)
    streams = rng.normal(size=(11, 80))
    rows = [np.round((-1)**i * streams[i, i:i+8*(i+1):i+1], 0) for i in range(8)]
    expected = []
    for i, stream in enumerate(streams):
        for off in range(9):
            for step in range(1, 9):
                z = stream[off:off+8*step:step]
                for j, y in enumerate(rows):
                    for sign in (-1, 1):
                        differences = sign * np.subtract.outer(y, y)
                        if np.all(differences * np.subtract.outer(z, z) >= 0):
                            expected.append((i, off, step, j, sign))
    got = probe(rows, 0, len(streams), streams=streams, width=8, offsets=9, batch=4)
    assert got["candidates"] == expected


def test_seed_endpoint_and_stride_larger_than_offsets(opencl):
    seed = 2**32-1
    x = np.random.RandomState(seed).randn(400)
    rows = [x[1::k][:45] for k in range(1, 9)]
    result = probe(rows, seed - 2, 2**32, width=25, offsets=2)
    assert result["candidates"] == [(seed, 1, k, k-1, 1) for k in range(1, 9)]


def test_overflow_is_explicit(opencl):
    row = np.random.RandomState(42).normal(size=32)
    with pytest.raises(RuntimeError, match="capacity"):
        probe([row, row], 42, 43, capacity=1)


def test_split_crowded_keys_with_rounding_ties(opencl):
    rng = np.random.default_rng(1778)
    z = rng.normal(size=(400, 16))
    # All primary comparisons go in the same direction. The unused comparisons
    # vary and include ties after rounding.
    z = np.sort(z.reshape(400, 8, 2), axis=2).reshape(400, 16)
    y = np.round(z, 1)
    bounds, ids, patterns = ordinal_index(np.vstack((y, -y)))
    _, extra, _ = _split_dense(bounds, ids, patterns)
    assert extra.max() > 0
    r = probe(y, 0, len(z), streams=z, width=16, strides=[1], offsets=1)
    assert set((i, 0, 1, i, 1) for i in range(len(z))) <= set(r["candidates"])


@pytest.mark.parametrize("opts", [
    dict(strides=[]), dict(strides=[0]), dict(strides=[65]), dict(width=65),
    dict(width=8.5), dict(offsets=0), dict(capacity=0), dict(streams=np.empty((100, 12))),
])
def test_invalid_requests(opts):
    with pytest.raises(ValueError):
        probe([np.arange(65)], 0, 1, **opts)


def test_verify_float32_decimal_grid():
    z = np.random.RandomState(42).randn(100)
    y = np.round(6.2 - 0.9*z, 2).astype(np.float32)
    hit, = verify([y], [(42, 0, 1, 0, -1)])
    assert hit["decimals"] == 2 and hit["model"] == "affine"


def test_optional_significant_digits_and_tail_change():
    z = np.random.RandomState(42).randn(84)
    x = 2.0 ** (2.47 + 2.8*z)
    y = np.array([round(float(v), min(9, 9-int(np.floor(np.log10(v))))) for v in x])
    bad = y.copy()
    bad[-1] = np.round(bad[-1] + 0.01, 9)
    rows = [y, bad]
    candidates = [(42, 0, 1, 0, 1), (42, 0, 1, 1, 1), (43, 0, 1, 0, 1)]
    assert not list(verify(rows, candidates))
    hit, = verify(rows, candidates, exp_significant=10)
    assert (hit["seed"], hit["row"], hit["model"]) == (42, 0, "exp")
    np.testing.assert_allclose([hit["a"], hit["b"]], np.log(2)*np.array([2.47, 2.8]),
                               atol=1e-9, rtol=0)
