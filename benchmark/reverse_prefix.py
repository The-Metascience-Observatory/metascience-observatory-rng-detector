"""Benchmark the reverse lookup in #9. See docs/reverse_prefix.md for limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

SEEDS = (0, 42, 188456, 1744137261, 2147483647)
CHUNK = 200_000  # Keep the synthetic corpus reproducible across runs.


def synthetic(start: int, count: int) -> np.ndarray:
    """Return a chunk of the synthetic corpus. Rows 0–4 are controls, 5 is rounded."""
    rows = np.random.default_rng(start + 77).standard_normal((count, 8))
    for i, seed in enumerate(SEEDS):
        if start <= i < start + count:
            z = np.random.RandomState(seed).randn(8)
            rows[i - start] = 3.58 + 0.25 * z if seed == 42 else (i - 31) + (0.3 + i) * z
    if start <= 5 < start + count:
        z = np.random.RandomState(42).randn(8)
        rows[5 - start] = np.minimum(np.round(99.943192 + 0.0625 * z, 2), 100.1)
    return rows


def verifies(x: np.ndarray, seed: int) -> bool:
    """Replay the entire row in float64 and check for a positive affine copy."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 8 or not np.isfinite(x).all():
        return False
    span = np.ptp(x)
    if span == 0 or not np.isfinite(span):
        return False
    z = np.random.RandomState(seed).randn(x.size)
    delta = (x - x.min()) / span - (z - z.min()) / np.ptp(z)
    return bool(np.max(np.abs(delta)) < 1e-9)


def run(rows: int | np.ndarray, start: int, stop: int, *, batch: int = 2**24,
        capacity: int = 4096) -> dict:
    """Index one prefix per row, then probe [start, stop). An integer requests synthetic rows."""
    if not 0 <= start < stop <= 2**32:
        raise ValueError("require 0 <= start < stop <= 2**32")
    if not 1 <= batch <= 2**32 or not 1 <= capacity < 2**31:
        raise ValueError("invalid batch size or output capacity")
    if isinstance(rows, int):
        n = rows
    else:
        if rows.ndim != 2 or rows.shape[1] < 8 or rows.dtype.kind not in "fiu":
            raise ValueError("expected a real numeric matrix with at least eight columns")
        n = len(rows)
    if not 1 <= n < 2**32:
        raise ValueError("row count must fit a nonzero uint32")

    import pyopencl as cl

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    if not queue.device.double_fp_config:
        raise RuntimeError("select an OpenCL device with fp64 via PYOPENCL_CTX")
    source = Path(__file__).with_suffix(".cl").read_text(encoding="utf-8")
    program = cl.Program(ctx, source).build()
    build, probe = program.build_index, program.probe

    buckets = 1 << (n - 1).bit_length()
    rw = cl.mem_flags.READ_WRITE
    heads = cl.Buffer(ctx, rw, 4 * buckets)
    links = cl.Buffer(ctx, rw, 4 * n)
    keys = cl.Buffer(ctx, rw, 8 * n)
    index = (np.uint32(buckets - 1), heads, links, keys)
    staging = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, 64 * min(n, CHUNK))
    result = np.empty(2 + 2 * capacity, dtype=np.uint32)
    output = cl.Buffer(ctx, rw, result.nbytes)

    t0 = perf_counter()
    cl.enqueue_fill_buffer(queue, heads, np.uint32(0), 0, heads.size)
    for offset in range(0, n, CHUNK):
        count = min(n - offset, CHUNK)
        x = (synthetic(offset, count) if isinstance(rows, int) else
             np.ascontiguousarray(rows[offset:offset + count, :8], dtype=np.float64))
        cl.enqueue_copy(queue, staging, x)
        build(queue, (count,), None, np.uint32(offset), *index, staging)
    queue.finish()
    t1 = perf_counter()

    cl.enqueue_fill_buffer(queue, output, np.uint32(0), 0, 8)
    for seed in range(start, stop, batch):
        size = min(batch, stop - seed)
        probe(queue, (size,), None, np.uint32(seed), *index, output, np.uint32(capacity))
    queue.finish()
    t2 = perf_counter()
    cl.enqueue_copy(queue, result, output)
    hits, flags = map(int, result[:2])
    if flags & 1:
        raise RuntimeError("exhausted the first MT block prefix while drawing normals")
    if flags & 2 or hits > capacity:
        raise RuntimeError("candidate capacity exceeded, increase --capacity or split the scan")
    candidates = sorted((int(s), int(i)) for s, i in result[2:2 + 2 * hits].reshape(-1, 2))

    verified = []
    for seed, row in candidates:
        if isinstance(rows, int):
            base = row // CHUNK * CHUNK
            x = synthetic(base, row - base + 1)[row - base]
        else:
            x = rows[row]
        if verifies(x, seed):
            verified.append((seed, row))

    return dict(device=queue.device.name, rows=n, start=start, stop=stop,
                index_bytes=heads.size + links.size + keys.size,
                build_seconds=t1 - t0, probe_seconds=t2 - t1,
                candidates=candidates, verified=verified)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--rows", type=int, default=CHUNK, help="number of synthetic rows")
    data.add_argument("--input", type=Path, help="numeric .npy matrix, one sequence per row")
    parser.add_argument("--start", type=int, default=0, help="first seed, inclusive")
    parser.add_argument("--stop", type=int, default=2**20, help="last seed, exclusive")
    parser.add_argument("--batch", type=int, default=2**24, help="seeds per GPU dispatch")
    parser.add_argument("--capacity", type=int, default=4096, help="max candidates per run")
    args = parser.parse_args()
    try:
        rows = args.rows
        if args.input:
            rows = np.load(args.input, mmap_mode="r", allow_pickle=False)
            if not isinstance(rows, np.ndarray):
                rows.close()
                parser.error("expected a single .npy array")
        report = run(rows, args.start, args.stop, batch=args.batch, capacity=args.capacity)
    except ImportError as exc:
        parser.error(f"{exc}. This benchmark requires pyopencl.")
    except (ValueError, RuntimeError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
