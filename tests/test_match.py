import numpy as np

from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered, scan_streams
from rngdetect.match.sorted_match import match_sorted
from rngdetect.sources.model import Provenance, Sequence


def seq(values, precision=1e-5, ordered=True):
    return Sequence(np.asarray(values, float), ordered, Provenance("test", "f", "", "fam", "x"), precision)


def pubpeer_fig5_program(seed=42):
    """The Fig. 5 program inferred on PubPeer: 16 groups of 400, mixture + clip, one seed."""
    order = ["NeuroSTORM", "SwiFT", "TFF", "BrainLM", "Com-brainTF", "LG-GNN", "BNT", "BrainGNN"]
    top1 = [93.4, 91.7, 89.8, 90.6, 88.6, 89.1, 85.3, 87.5]
    mapc = [92.5, 90.1, 87.3, 88.7, 86.9, 87.5, 82.2, 85.5]
    np.random.seed(seed)
    groups = {}
    for metric, centres in [("top1", top1), ("map", mapc)]:
        for model, c in zip(order, centres):
            v = np.concatenate([np.random.normal(c, 3, 300), np.random.normal(c, 6, 80),
                                c + np.random.uniform(10, 14, 10), c - np.random.uniform(10, 14, 10)])
            groups[(metric, model)] = np.clip(v, 0, 100)
    return groups


def test_ordered_finds_block_structure_of_pubpeer_program(small_index_dir):
    ix = StreamIndex(small_index_dir)
    groups = pubpeer_fig5_program()
    # SwiFT (2nd group): its sd-3 block sits at offset 394 of the even normal stream.
    v = groups[("top1", "SwiFT")]
    blocks = match_ordered(seq(20 + 2.5 * v, precision=1e-6), ix)
    assert blocks and all(ix.seed(b.stream_id) == 42 for b in blocks)
    first = [b for b in blocks if b.obs_start == 0][0]
    assert ix.spec(first.stream_id).name == "numpy_legacy:normal:even"
    assert first.obs_end == 300 and first.offset == 394
    second = [b for b in blocks if b.obs_start == 300][0]
    assert second.obs_end == 380 and second.offset == 394            # same stream, continuing positions
    assert abs(second.fit.b / first.fit.b - 2.0) < 1e-6                # sd 6 vs sd 3
    # BNT (7th group, centre 85.3): nothing clips, so both uniform blocks are recoverable.
    v = groups[("top1", "BNT")]
    blocks = match_ordered(seq(20 + 2.5 * v, precision=1e-6), ix)
    uni = sorted([b for b in blocks if ix.spec(b.stream_id).family == "uniform"], key=lambda b: b.obs_start)
    assert [(b.obs_start, b.obs_end) for b in uni] == [(380, 390), (390, 400)]
    assert uni[1].offset == uni[0].offset                               # one aligned offset, consecutive draws
    assert uni[0].fit.b > 0 > uni[1].fit.b                               # +U(10,14) then -U(10,14)


def test_ordered_handles_clipping(small_index_dir):
    ix = StreamIndex(small_index_dir)
    groups = pubpeer_fig5_program()
    v = groups[("top1", "NeuroSTORM")]
    assert (v == 100).sum() >= 2                     # the program clips several points at 100
    blocks = match_ordered(seq(v, precision=1e-6), ix)
    first = [b for b in blocks if b.obs_start == 0][0]
    assert first.offset == 0 and first.obs_end == 300
    assert any(v[i] == 100 for i in first.clipped)


def test_ordered_rejects_real_data(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.default_rng(2718281828)
    for _ in range(10):
        assert match_ordered(seq(rng.normal(0, 1, 200)), ix) == []
        assert match_ordered(seq(np.cumsum(rng.normal(0, 1, 200))), ix) == []


def test_sorted_finds_shuffled_pubpeer_fig6b(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.RandomState(123)
    probs = {}
    for group, n_high in [("Placebo", 17), ("DMT-harmine", 18)]:
        p = np.concatenate([rng.uniform(0.90, 0.99, n_high), rng.uniform(0.01, 0.49, 20 - n_high)])
        rng.shuffle(p)
        probs[group] = p
    y = 281.1287780762 - 69.2637023926 * probs["Placebo"]        # PDF-like vertical coordinates
    s = seq(y, precision=1e-6)
    assert match_ordered(s, ix) == []                              # shuffled: ordered stage must miss
    hits = match_sorted(s, ix, stream_ids=ix.stream_ids_for_seeds([123]))
    assert hits
    top = hits[0]
    assert ix.spec(top.stream_id).name == "numpy_legacy:uniform"
    assert top.offset == 0 and top.n == 17


def test_sorted_rejects_real_data(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.default_rng(31337)
    for _ in range(5):
        assert match_sorted(seq(rng.normal(0, 1, 30)), ix, max_offset=1500) == []
        assert match_sorted(seq(rng.uniform(0, 1, 30)), ix, max_offset=1500) == []


def test_scan_streams_with_known_seed(small_index_dir):
    ix = StreamIndex(small_index_dir)
    groups = pubpeer_fig5_program()
    v = groups[("map", "BrainGNN")]                      # 16th group: deep into the streams
    s = seq(20 + 2.5 * v, precision=1e-6)
    blocks = scan_streams(s, ix, ix.stream_ids_for_seeds([42]))
    starts = sorted((b.obs_start, b.obs_end) for b in blocks)
    assert (0, 300) in starts and (300, 380) in starts


def test_reseeding_per_group_gives_negative_offsets(small_index_dir):
    ix = StreamIndex(small_index_dir)
    groups = []
    for c in (10.0, 20.0, 30.0):
        np.random.seed(5)                               # common mistake: reseed inside the loop
        groups.append(np.random.normal(c, 2, 30))
    v = np.concatenate(groups)
    blocks = match_ordered(seq(v, precision=1e-9), ix)
    spans = sorted((b.obs_start, b.obs_end, b.stream_position) for b in blocks if ix.seed(b.stream_id) == 5)
    assert spans == [(0, 30, 0), (30, 60, 0), (60, 90, 0)]


def test_coarse_two_decimal_column_found_by_correlation_scan(small_index_dir):
    ix = StreamIndex(small_index_dir)
    np.random.seed(42)
    col = np.round(np.random.normal(0.85, 0.05, 30), 2)
    s = seq(col, precision=0.005)
    assert ix.usable_fraction(col, 0.005) < 0.5
    blocks = match_ordered(s, ix, coarse_streams=ix.stream_ids_for_seeds([42, 123, 0, 1, 2]))
    assert blocks and ix.seed(blocks[0].stream_id) == 42 and blocks[0].stream_position == 0 and blocks[0].n == 30


def test_short_coarse_matches_are_rejected(small_index_dir):
    ix = StreamIndex(small_index_dir)
    rng = np.random.default_rng(55)
    for _ in range(3):
        col = np.round(rng.uniform(0, 1, 200), 3)
        assert match_ordered(seq(col, precision=5e-4), ix) == []



def test_scan_streams_stops_at_deadline(small_index_dir):
    import time
    ix = StreamIndex(small_index_dir)
    s = seq(20 + 2.5 * pubpeer_fig5_program()[("map", "BrainGNN")], precision=1e-6)
    ids = ix.stream_ids_for_seeds([42])
    assert scan_streams(s, ix, ids, deadline=time.time() - 1) == []          # past: nothing scanned
    assert scan_streams(s, ix, ids, deadline=time.time() + 600)              # ample: same as no deadline


def test_verify_shard_counts_candidates_past_the_limits(small_index_dir, monkeypatch):
    from rngdetect.corpus import europepmc as E
    ix = StreamIndex(small_index_dir)
    s = seq(20 + 2.5 * pubpeer_fig5_program()[("map", "BrainGNN")], precision=1e-6)
    sid = int(ix.stream_ids_for_seeds([42])[0])
    task = ("u", [(0, s.values, 1e-6, s.provenance.to_dict(), None, None)], [[(1, sid, 0)]], [[]])
    monkeypatch.setitem(E._W, "index", ix)
    out = E.verify_shard(task)
    assert out["candidates_cut"] == out["candidates_left"] == out["verify_errors"] == 0
    monkeypatch.setattr(E, "CANDIDATES_SECONDS", -1)
    out = E.verify_shard(task)
    assert out["candidates_left"] == 1 and out["hits"] == []
