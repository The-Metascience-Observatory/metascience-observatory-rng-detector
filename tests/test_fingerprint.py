import numpy as np

from rngdetect.generators import SPEC_BY_NAME, generate
from rngdetect.index.lookup import StreamIndex


def test_roundtrip_affine_with_noise(small_index_dir):
    ix = StreamIndex(small_index_dir)
    spec = SPEC_BY_NAME["numpy_legacy:normal:even"]
    stream = generate(spec, 7, 8000)
    block = stream[50:80]
    rng = np.random.default_rng(0)
    observed = 100.0 - 3.2 * block + rng.uniform(-1e-5, 1e-5, len(block))   # flipped axis + PDF-level noise
    cands = ix.query(observed, precision=1e-5)
    assert cands, "no candidates"
    top = cands[0]
    assert ix.spec(top.stream_id).name == spec.name
    assert ix.seed(top.stream_id) == 7
    assert top.offset == 50
    assert top.support >= 3


def test_rounded_tabular_values_still_found(small_index_dir):
    ix = StreamIndex(small_index_dir)
    stream = generate(SPEC_BY_NAME["numpy_legacy:uniform"], 42, 8000)
    observed = np.round(0.8 + 0.15 * stream[:40], 3)      # three-decimal spreadsheet values
    cands = ix.query(observed, precision=5e-4)
    assert cands and ix.seed(cands[0].stream_id) == 42 and cands[0].offset == 0


def test_real_data_has_no_candidates(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.default_rng(987654321)      # not an indexed seed/generator combination
    for _ in range(20):
        obs = rng.normal(50, 10, 60)
        assert ix.query(obs, precision=1e-5) == []


def test_restrict_streams(small_index_dir):
    ix = StreamIndex(small_index_dir)
    stream = generate(SPEC_BY_NAME["python_random:normal:even"], 3, 8000)
    obs = 10 + 2 * stream[100:130]
    only = ix.stream_ids_for_seeds([3])
    cands = ix.query(obs, precision=1e-9, min_support=2, restrict_streams=only)
    assert cands and ix.seed(cands[0].stream_id) == 3 and cands[0].offset == 100


def _entries(ix, values, precision):
    """Index entries a full lookup of `values` covers (what lookup.PATHOLOGICAL is compared with)."""
    from rngdetect.index.lookup import key_ranges
    qlo, qhi, _, _ = key_ranges(values, precision)
    return sum(int((np.searchsorted(k, qhi, "right") - np.searchsorted(k, qlo, "left")).clip(0).sum())
               for k, _, _ in ix.shards)


def test_long_rounded_column_found_on_a_prefix(small_index_dir, monkeypatch):
    """A long column of whole numbers 0-1000 (round(rand*1000), the Nature Aging 2023 p16 table) covers
    too many index entries to look up whole; its prefix is looked up instead and finds the stream."""
    from rngdetect.index import lookup
    ix = StreamIndex(small_index_dir)
    stream = generate(SPEC_BY_NAME["numpy_legacy:uniform"], 42, 8000)
    observed = np.round(stream[10:4010] * 1000)
    monkeypatch.setattr(lookup, "PATHOLOGICAL", _entries(ix, observed, 0.5) // 5)
    cands = ix.query(observed, precision=0.5)
    assert cands and ix.seed(cands[0].stream_id) == 42 and cands[0].offset == 10
    assert ix.prefix_lookups == 1 and ix.lookups_given_up == 0


def test_lookup_given_up_is_counted(small_index_dir, monkeypatch):
    from rngdetect.index import lookup
    ix = StreamIndex(small_index_dir)
    stream = generate(SPEC_BY_NAME["numpy_legacy:uniform"], 42, 8000)
    monkeypatch.setattr(lookup, "PATHOLOGICAL", 0)
    assert ix.query(np.round(stream[:500] * 1000), precision=0.5) == []
    assert ix.lookups_given_up == 1 and ix.prefix_lookups == 0
