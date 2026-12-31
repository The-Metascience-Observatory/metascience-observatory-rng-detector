"""Check CPU replay independently of the optional OpenCL prefix benchmark."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

script = Path(__file__).resolve().parents[1] / "benchmark" / "reverse_prefix.py"
spec = importlib.util.spec_from_file_location("reverse_prefix", script)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def test_planted_prefixes():
    rows = rp.synthetic(0, 6)
    assert rows.shape == (6, 8)
    for i, seed in enumerate(rp.SEEDS):
        assert rp.verifies(rows[i], seed)
    assert not rp.verifies(rows[5], 42)  # rounded to two decimals


def test_replay_uses_the_whole_sequence():
    x = 2.5 * np.random.RandomState(42).randn(20) - 7
    assert rp.verifies(x, 42)
    assert not rp.verifies(x, 43)
    assert not rp.verifies(-x, 42)
    x[-1] += 0.1
    assert not rp.verifies(x, 42)


@pytest.mark.parametrize("x", [np.ones(8), np.r_[np.arange(7), np.nan]])
def test_invalid_prefix(x):
    assert not rp.verifies(x, 42)


@pytest.mark.parametrize("start, stop", [(-1, 1), (1, 1), (5, 2), (0, 2**32 + 1)])
def test_bad_seed_range(start, stop):
    with pytest.raises(ValueError):
        rp.run(rp.synthetic(0, 6), start, stop)


@pytest.mark.parametrize("shape", [(8,), (2, 7)])
def test_bad_input_shape(shape):
    with pytest.raises(ValueError):
        rp.run(np.zeros(shape), 0, 1)


@pytest.fixture(scope="module")
def opencl():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(f"No usable OpenCL context: {exc}")
    if not ctx.devices[0].double_fp_config:
        pytest.skip("Selected OpenCL device lacks fp64")


def test_duplicate_keys_and_invalid_rows(opencl):
    x = rp.synthetic(0, 6)
    rows = np.vstack([x, x[1], np.ones(8), np.full(8, np.nan)])
    result = rp.run(rows, 0, 45, batch=17)
    expected = [(0, 0), (42, 1), (42, 6)]
    assert sorted(result["candidates"]) == expected
    assert sorted(result["verified"]) == expected


def test_unsigned_seed_boundary(opencl):
    seed = 2**32 - 1
    x = np.random.RandomState(seed).randn(8)
    result = rp.run(x[None, :], seed - 4, 2**32, batch=2)
    assert result["verified"] == [(seed, 0)]


def test_gpu_prefixes_agree_with_numpy(opencl):
    start = 2**31 - 64
    rows = np.stack([np.random.RandomState(start + i).randn(24) for i in range(128)])
    rows[0, -1] += 0.01  # prefix matches, full replay must fail
    result = rp.run(rows, start, start + len(rows), batch=31)
    expected = [(start + i, i) for i in range(len(rows))]
    assert result["candidates"] == expected
    assert result["verified"] == expected[1:]


def test_overflow_is_not_silent(opencl):
    x = rp.synthetic(0, 6)[1]
    with pytest.raises(RuntimeError, match="capacity"):
        rp.run(np.stack([x, x]), 42, 43, capacity=1)
