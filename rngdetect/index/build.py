"""Build the stream index: raw streams memmap + one sorted fingerprint shard per stream spec.

Sharding keeps peak memory to one spec's fingerprints (one of 29 shards in the main index) and lets a new
generator be added by building one more shard.
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import config
from ..generators import STREAM_SPECS, StreamSpec, generate, generate_many
from ..generators.seeds import default_seeds
from .fingerprint import MAX_ABS_T, STANDARD_IQR, buckets, pack


def _gen_chunk(args):
    spec_name, seeds, length = args
    from ..generators import SPEC_BY_NAME
    spec = SPEC_BY_NAME[spec_name]
    return np.stack([generate(spec, s, length) for s in seeds])


def _streams_for_spec(spec: StreamSpec, seeds: list[int], length: int, jobs: int) -> np.ndarray:
    if (spec.generator == "r_mt" or spec.generator.startswith(("matlab", "stata_", "vba_", "atp_"))
            or jobs <= 1 or len(seeds) < 64):
        return generate_many(spec, seeds, length)
    chunks = [seeds[i:i + 64] for i in range(0, len(seeds), 64)]
    with Pool(jobs) as pool:
        parts = pool.map(_gen_chunk, [(spec.name, c, length) for c in chunks])
    return np.concatenate(parts)


def _fingerprints(block: np.ndarray, fp_length: int, min_span: float, row0: int, rows_per_part: int = 128):
    """Keys, stream ids and positions for every valid 4-window of each row, processed in row chunks."""
    keys, ids, pos = [], [], []
    for r0 in range(0, block.shape[0], rows_per_part):
        b = block[r0:r0 + rows_per_part, :fp_length]
        d = b[:, 3:] - b[:, :-3]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (b[:, 1:-2] - b[:, :-3]) / d
            t2 = (b[:, 2:-1] - b[:, :-3]) / d
        ok = (np.abs(d) >= min_span) & (np.abs(t1) <= MAX_ABS_T) & (np.abs(t2) <= MAX_ABS_T)
        rr, ww = np.nonzero(ok)
        keys.append(pack(buckets(t1[rr, ww]), buckets(t2[rr, ww])))
        ids.append((rr + r0 + row0).astype(np.int32))
        pos.append(ww.astype(np.int32))
        del d, t1, t2, ok
    return np.concatenate(keys), np.concatenate(ids), np.concatenate(pos)


def build_index(out_dir: Path | None = None, seeds: list[int] | None = None,
                raw_length: int = config.RAW_LENGTH, fp_length: int = config.FINGERPRINT_LENGTH,
                jobs: int = 8, specs: list[StreamSpec] | None = None, log=print) -> Path:
    out_dir = Path(out_dir or config.index_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds or default_seeds())
    specs = list(specs or [s for s in STREAM_SPECS if not s.generator.startswith(config.OPT_IN_GENERATORS)])
    fp_length = min(fp_length, raw_length)

    plan = [(spec, spec.index_seeds(seeds)) for spec in specs]
    rows = sum(len(ss) for _, ss in plan)
    streams = np.lib.format.open_memmap(out_dir / "streams.npy", mode="w+", dtype=np.float64,
                                        shape=(rows, raw_length))
    meta_streams: list[dict] = []
    shards: list[dict] = []
    row = 0
    n_fp = 0
    t0 = time.time()
    for k, (spec, ok_seeds) in enumerate(plan):
        log(f"[{time.time()-t0:6.1f}s] {spec.name}: {len(ok_seeds)} seeds x {raw_length}")
        if not ok_seeds:               # e.g. decoy seeds are all above a generator's largest seed
            log("  skipped: no seed in this generator's range")
            continue
        try:
            block = _streams_for_spec(spec, ok_seeds, raw_length, jobs)
        except RuntimeError as e:  # e.g. R missing
            log(f"  skipped: {e}")
            continue
        streams[row:row + len(ok_seeds)] = block
        for i, s in enumerate(ok_seeds):
            meta_streams.append({"id": row + i, "spec": spec.name, "seed": int(s)})
        min_span = config.MIN_SPAN_FRACTION * STANDARD_IQR[spec.family]
        keys, ids, pos = _fingerprints(block, fp_length, min_span, row)
        del block
        order = np.argsort(keys, kind="stable")
        name = f"shard{k:02d}"
        np.save(out_dir / f"{name}_keys.npy", keys[order])
        np.save(out_dir / f"{name}_ids.npy", ids[order])
        np.save(out_dir / f"{name}_pos.npy", pos[order])
        shards.append({"name": name, "spec": spec.name, "n": int(len(keys))})
        n_fp += len(keys)
        del keys, ids, pos, order
        row += len(ok_seeds)
    streams.flush()
    del streams
    if row < rows:  # some spec skipped: shrink the memmap by rewriting
        arr = np.load(out_dir / "streams.npy", mmap_mode="r")[:row]
        np.save(out_dir / "streams_tmp.npy", np.ascontiguousarray(arr))
        del arr
        (out_dir / "streams_tmp.npy").replace(out_dir / "streams.npy")
    meta = {"raw_length": raw_length, "fp_length": fp_length, "bucket": config.BUCKET,
            "min_span_fraction": config.MIN_SPAN_FRACTION, "n_streams": row,
            "n_fingerprints": int(n_fp), "seeds": seeds, "streams": meta_streams, "shards": shards}
    (out_dir / "meta.json").write_text(json.dumps(meta))
    log(f"[{time.time()-t0:6.1f}s] done: {row} streams, {n_fp:,} fingerprints in {len(shards)} shards -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    build_index(jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
