"""File-type native tier: a .dta column from Stata's generator at a seed outside the shortlist is
found without --deep, while the same column in a .csv is not (only shortlist seeds get the coarse
scan there)."""

import numpy as np

from rngdetect import config
from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.index.lookup import StreamIndex
from rngdetect.screen import native_stream_ids, native_suffix, screen_sequences
from rngdetect.sources.model import Provenance, Sequence


def _column(file: str) -> Sequence:
    u = np.asarray(generate(SPEC_BY_NAME["stata_mt64:uniform"], 20, 400))[300:360]
    vals = np.round(10 + 5 * u, 1)                     # coarse: one decimal
    return Sequence(vals, True, Provenance("tabular", file, "", "score", "column"), 0.05, "data")


def test_native_suffix_and_ids(small_index_dir):
    assert native_suffix("a/b.zip::inner/x.DTA") == ".dta"
    index = StreamIndex(small_index_dir)
    ids = native_stream_ids(index, ".dta")
    assert ids is not None and all(index.spec(i).generator.startswith("stata_") for i in ids)
    assert native_stream_ids(index, ".csv") is None
    sav = native_stream_ids(index, ".sav")                 # SPSS MT uniform = NumPy legacy uniform
    assert sav is not None and all(index.spec(i).name.startswith("numpy_legacy:uniform") for i in sav)


def test_native_tier_finds_off_shortlist_seed(small_index_dir):
    assert 20 not in config.SHORTLIST_SEEDS
    index = StreamIndex(small_index_dir)
    hits = screen_sequences([_column("study.dta")], index)
    assert hits and hits[0].seed == 20 and hits[0].generator.startswith("stata_mt64")
    assert hits[0].extra.get("native_tier") == ".dta"
    assert not screen_sequences([_column("study.csv")], index)
