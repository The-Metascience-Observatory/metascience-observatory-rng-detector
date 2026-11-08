"""Each indexed stream must equal what the real library emits, including after interleaved draws."""

import random

import numpy as np
import pytest
import scipy.stats as st

from rngdetect.generators import SPEC_BY_NAME, generate, generate_many
from rngdetect.generators.r_mt import rscript_available


def window_of(stream, block, tol=1e-12):
    """Return the offset at which `block` occurs contiguously in `stream`, or None."""
    n = len(block)
    for k in range(len(stream) - n + 1):
        if abs(stream[k] - block[0]) < tol and np.allclose(stream[k:k + n], block, atol=tol):
            return k
    return None


def test_numpy_legacy_program_blocks_are_windows():
    normal_even = generate(SPEC_BY_NAME["numpy_legacy:normal:even"], 42, 3000)
    normal_odd = generate(SPEC_BY_NAME["numpy_legacy:normal:odd"], 42, 3000)
    uniform = generate(SPEC_BY_NAME["numpy_legacy:uniform"], 42, 3000)
    np.random.seed(42)
    a = np.random.normal(93.4, 3, 300)
    b = np.random.normal(93.4, 6, 80)
    u = np.random.uniform(10, 14, 20)
    c = np.random.normal(91.7, 3, 300)
    assert window_of(normal_even, (a - 93.4) / 3) == 0
    assert window_of(normal_even, (b - 93.4) / 6) == 300
    assert window_of(uniform, (u - 10) / 4) is not None
    assert window_of(normal_even, (c - 91.7) / 3) == 394
    np.random.seed(42)
    np.random.normal(0, 1, 380)
    np.random.uniform(0, 1, 21)
    d = np.random.normal(0, 1, 100)
    assert window_of(normal_even, d) is None
    assert window_of(normal_odd, d) is not None


def test_scipy_uses_numpy_legacy_streams():
    assert np.allclose(st.norm.rvs(size=50, random_state=7), generate(SPEC_BY_NAME["numpy_legacy:normal:even"], 7, 50))
    assert np.allclose(st.uniform.rvs(size=50, random_state=7), generate(SPEC_BY_NAME["numpy_legacy:uniform"], 7, 50))
    np.random.seed(7)
    assert np.allclose(st.norm.rvs(size=50), generate(SPEC_BY_NAME["numpy_legacy:normal:even"], 7, 50))


def test_numpy_pcg64_and_mt19937_generator():
    rng = np.random.default_rng(123)
    assert np.allclose(rng.normal(5, 2, 40), 5 + 2 * generate(SPEC_BY_NAME["numpy_pcg64:normal"], 123, 40))
    rng = np.random.default_rng(123)
    rng.normal(size=17)
    block = rng.uniform(-1, 1, 30)
    stream = generate(SPEC_BY_NAME["numpy_pcg64:uniform"], 123, 200)
    assert window_of(stream, (block + 1) / 2) is not None
    g = np.random.Generator(np.random.MT19937(5))
    assert np.allclose(g.random(20), generate(SPEC_BY_NAME["numpy_mt19937:uniform"], 5, 20))
    assert not np.allclose(generate(SPEC_BY_NAME["numpy_mt19937:uniform"], 5, 20),
                           generate(SPEC_BY_NAME["numpy_legacy:uniform"], 5, 20))


def test_python_random_streams():
    random.seed(99)
    vals = [random.uniform(10, 20) for _ in range(30)]
    assert np.allclose((np.array(vals) - 10) / 10, generate(SPEC_BY_NAME["python_random:uniform"], 99, 30))
    random.seed(99)
    g = [random.gauss(0, 1) for _ in range(30)]
    assert np.allclose(g, generate(SPEC_BY_NAME["python_random:normal:even"], 99, 30))
    random.seed(99)
    random.random()
    g_odd = [random.gauss(0, 1) for _ in range(30)]
    assert np.allclose(g_odd, generate(SPEC_BY_NAME["python_random:normal:odd"], 99, 30))
    random.seed(99)
    nv = [random.normalvariate(0, 1) for _ in range(30)]
    assert np.allclose(nv, generate(SPEC_BY_NAME["python_random:normal:normalvariate"], 99, 30))


@pytest.mark.skipif(not rscript_available(), reason="R not installed")
def test_r_streams_match_rscript_and_batch():
    import subprocess
    one = subprocess.run(["Rscript", "--vanilla", "-e", "set.seed(42); cat(sprintf('%.15g', rnorm(5)), sep='\\n')"],
                         capture_output=True, text=True, check=True).stdout.split()
    expected = np.array([float(x) for x in one])
    got = generate(SPEC_BY_NAME["r_mt:normal:even"], 42, 5)
    assert np.allclose(got, expected, atol=1e-12)
    many = generate_many(SPEC_BY_NAME["r_mt:uniform"], [1, 2, 3], 10)
    assert many.shape == (3, 10)
    assert np.allclose(many[1], generate(SPEC_BY_NAME["r_mt:uniform"], 2, 10))
    odd = subprocess.run(["Rscript", "--vanilla", "-e", "set.seed(42); invisible(runif(1)); cat(sprintf('%.15g', rnorm(5)), sep='\\n')"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert np.allclose(generate(SPEC_BY_NAME["r_mt:normal:odd"], 42, 5), [float(x) for x in odd], atol=1e-12)


def test_word_shift_streams_after_shuffle():
    rng = np.random.RandomState(123)
    p = np.concatenate([rng.uniform(0.90, 0.99, 17), rng.uniform(0.01, 0.49, 3)])
    rng.shuffle(p)
    hi = rng.uniform(0.90, 0.99, 18)
    u = (hi - 0.90) / 0.09
    assert window_of(generate(SPEC_BY_NAME["numpy_legacy:uniform"], 123, 300), u) is None
    assert window_of(generate(SPEC_BY_NAME["numpy_legacy:uniform:w1"], 123, 300), u) is not None
    R = random.Random(9)
    R.shuffle(list(range(8)))
    R.getrandbits(32)                                  # make the consumed word count odd for sure
    x = [R.random() for _ in range(10)]
    pure = generate(SPEC_BY_NAME["python_random:uniform"], 9, 200)
    w1 = generate(SPEC_BY_NAME["python_random:uniform:w1"], 9, 200)
    assert (window_of(pure, x) is not None) != (window_of(w1, x) is not None)
