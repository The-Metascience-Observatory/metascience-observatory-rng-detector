"""Reverse lookup tests using known outputs of the legacy NumPy generator."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
try:
    import rounded_windows as rw
finally:
    sys.path.pop(0)


def sample(seed, length, offset=0):
    z = np.random.RandomState(seed).randn(length + offset)[offset:]
    return np.minimum(np.round(99.943192 + 0.0625 * z, 2), 100.1)


def hits(result):
    return [(h["seed"], h["rng_offset"], h["row"], h["column"])
            for h in result["verified"]]


@pytest.fixture(scope="module")
def opencl():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(f"No usable OpenCL context: {exc}")
    if not ctx.devices[0].double_fp_config:
        pytest.skip("Selected OpenCL device lacks fp64")
    return ctx


@pytest.mark.parametrize("width", [8, 9, 17, 64])
def test_ordinal_index_preserves_ties(width):
    rng = np.random.default_rng(8989)
    z = rng.normal(size=(201, width))
    y = np.round(z, 0)
    bounds, ids, patterns = rw.ordinal_index(y)
    k = (len(bounds) - 1).bit_length() - 1
    assert len(ids) <= len(y) * 6
    for row, data in enumerate(z):
        key = sum(int(data[-1-2*i] > data[-2-2*i]) << i for i in range(k))
        assert list(ids[bounds[key]:bounds[key+1]]).count(row) == 1
        for lag in (1, 2):
            bits = sum(int(data[-1-i] > data[-1-lag-i]) << i for i in range(width-lag))
            required, mask = map(int, patterns[row, 2*lag-2:2*lag])
            assert (bits ^ required) & mask == 0


@pytest.mark.parametrize("kw", [
    {"offsets": 0}, {"window": 7}, {"window": 13}, {"batch": 0},
    {"decimals": -1}, {"capacity": 0}, {"cap": 0.001}, {"cap": 99.},
])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        rw.run(sample(42, 12)[None], 0, 2, **kw)


@pytest.mark.parametrize("value", [np.nan, np.inf, 99.933, 100.2, -1e9])
def test_validation_beyond_prefix(value):
    row = sample(42, 80)
    row[-1] = value
    with pytest.raises(ValueError):
        rw.run(row[None], 0, 2, cap=100.1)


def test_constant_windows_do_not_consume_output_capacity():
    result = rw.run(np.zeros((1, 8)), 0, 257, offsets=256, capacity=1)
    assert result["skipped_constant"] == 1
    assert not result["candidates"]
    assert not hits(result)
    row = np.r_[np.zeros(64), 1.0]
    assert rw._positions(row[None], 65).tolist() == [0]


def test_window_positions_match_explicit_slices():
    rows = np.random.default_rng(11).integers(0, 2, size=(8, 50))
    rows[2, 8:31] = 0
    rows[5] = 1
    for size in (8, 17, 33, 49, 50):
        windows = np.lib.stride_tricks.sliding_window_view(rows, size, axis=1)
        expected = np.flatnonzero(np.ptp(windows, axis=-1))
        np.testing.assert_array_equal(rw._positions(rows, size), expected)


def test_short_rounded_scan_matches_cpu_enumeration(opencl):
    rows = np.stack([sample(1, 12, 3), sample(12, 12, 2), sample(23, 12, 0)])
    rows = np.vstack([np.zeros(12), rows])
    expected = []
    for seed in range(24):
        z = np.random.RandomState(seed).randn(16)
        for offset in range(9):
            for i, row in enumerate(rows):
                for j in range(5):
                    if rw.fit_rounded(z[offset:offset+8], row[j:j+8], 2, 100.1):
                        expected.append((seed, offset, i, j))
    result = rw.run(rows.astype("f4"), 0, 24, offsets=9, cap=100.1, window=8, batch=7)
    assert len(expected) >= 15
    assert hits(result) == expected


def test_generated_normals_across_multiple_twists(opencl):
    import pyopencl as cl

    queue = cl.CommandQueue(opencl)
    draw = rw.build_program(opencl).draw_normals
    count = 7
    start = 2**32 - count
    state = cl.Buffer(opencl, cl.mem_flags.READ_WRITE, count * 624 * 4)
    for length in (1, 17, 40, 41, 16063):
        data = np.empty((length, count), dtype=np.float64)
        buf = cl.Buffer(opencl, cl.mem_flags.WRITE_ONLY, data.nbytes)
        draw(queue, (count,), None, np.uint32(start), np.uint32(length), state, buf)
        cl.enqueue_copy(queue, data, buf)
        for lane in range(count):
            expected = np.random.RandomState(start + lane).randn(length)
            np.testing.assert_allclose(data[:, lane], expected, rtol=2e-14, atol=2e-14)


def test_capped_and_rounded_with_deep_offset(opencl):
    row = sample(42, 12005, 15639)
    data = np.stack([row, row, row])
    data[1, -1] = 98.0
    result = rw.run(data, 40, 45, offsets=15640, cap=100.1, batch=3)
    assert result["candidates"] == 3
    assert hits(result) == [(42, 15639, 0, 0), (42, 15639, 2, 0)]
    assert not hits(rw.run(row[None], 42, 43, offsets=15639, cap=100.1))


def test_slide_both_sides_and_skip_flat_windows(opencl):
    row = np.pad(sample(42, 24, 315), [30, 32], constant_values=0.)
    result = rw.run(row[None], 0, 51, offsets=320, window=24, cap=100.1, batch=11)
    assert hits(result) == [(42, 315, 0, 30)]
    assert result["skipped_constant"] == 16


def test_integers_and_short_stream_at_uint32_boundary(opencl):
    seed = 2**32 - 1
    z = np.random.RandomState(seed).randn(40)[15:]
    row = np.round(1 + 2.5 * z).astype(int)
    result = rw.run(row[None], seed-6, 2**32, offsets=16, decimals=0, batch=3)
    assert hits(result) == [(seed, 15, 0, 0)]


def test_capacity_is_enforced(opencl):
    rows = np.tile(sample(42, 12), (2, 1))
    with pytest.raises(RuntimeError, match="capacity"):
        rw.run(rows, 42, 43, capacity=1)
