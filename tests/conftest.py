import os

# Parallel runs (pytest-xdist, `-n auto` in pyproject.toml): each worker does one thing at a time.
# One BLAS thread per worker (set before numpy loads, which is below), and a lower CPU priority, so
# the machine stays usable while the suite runs.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_var, "1")
    try:
        os.nice(5)
    except OSError:
        pass

import pytest

from rngdetect.generators import STREAM_SPECS

#: Cores left free for the rest of the machine, and memory (GiB) to keep in reserve on top of what
#: the workers need. RNGDETECT_TEST_WORKERS=N overrides the worker count.
FREE_CORES = 4
FREE_MEM_GIB = 8
#: Memory of one worker (GiB): 16 workers peaked at 20-21 GiB together, the largest at 2.0 GiB
#: (2026-12-13). Workers are capped so that WORKER_MEM_GIB x workers fits in the memory available
#: after FREE_MEM_GIB.
WORKER_MEM_GIB = 1.5


def _available_gib() -> float | None:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def pytest_xdist_auto_num_workers(config):
    """`-n auto`: the cores minus FREE_CORES, fewer if memory is short; at least 1."""
    if os.environ.get("RNGDETECT_TEST_WORKERS"):
        return max(1, int(os.environ["RNGDETECT_TEST_WORKERS"]))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    n = cores - FREE_CORES
    mem = _available_gib()
    if mem is not None:
        n = min(n, int((mem - FREE_MEM_GIB) // WORKER_MEM_GIB))
    return max(1, n)
from rngdetect.index.build import build_index

# Tiny index shared by tests: a handful of seeds, short streams, no R dependency at test time.
TEST_SEEDS = list(range(0, 24)) + [42, 123]


@pytest.fixture(autouse=True)
def _raster_off_after_each_test():
    """`screen_file(raster=True)` turns raster reading on for the process; no test inherits it."""
    yield
    from rngdetect.sources import registry
    registry.set_raster(False)
    registry.set_column_pairs(False)


@pytest.fixture(scope="session")
def small_index_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("index")
    specs = [s for s in STREAM_SPECS if s.generator != "r_mt" and not s.generator.startswith("spss_")]  # SPSS: user export
    build_index(d, seeds=TEST_SEEDS, raw_length=8000, fp_length=8000, jobs=1, specs=specs, log=lambda *a: None)
    return d
