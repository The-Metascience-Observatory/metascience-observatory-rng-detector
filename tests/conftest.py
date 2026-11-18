import os
import numpy as np
import pytest

from rngdetect.generators import STREAM_SPECS
from rngdetect.index.build import build_index

# Tiny index shared by tests: a handful of seeds, short streams, no R dependency at test time.
TEST_SEEDS = list(range(0, 24)) + [42, 123]


@pytest.fixture(scope="session")
def small_index_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("index")
    specs = [s for s in STREAM_SPECS if s.generator != "r_mt" and not s.generator.startswith("spss_")]  # SPSS: user export
    build_index(d, seeds=TEST_SEEDS, raw_length=8000, fp_length=8000, jobs=1, specs=specs, log=lambda *a: None)
    return d
