"""Reverse lookup of rounded data at arbitrary offsets in a bounded normal stream."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .rounded_fit import fit_rounded
else:
    from rounded_fit import fit_rounded


def build_program(ctx):
    import pyopencl as cl

    files = ("reverse_prefix.cl", "normal_stream.cl", "ordinal_windows.cl")
    return cl.Program(ctx, "\n".join(Path(__file__).with_name(f).read_text("utf-8")
                                     for f in files)).build()


def _pack(bits):
    """Most recent comparison in the low bit."""
    out = np.zeros(len(bits), dtype="<u8")
    packed = np.packbits(bits[:, ::-1], axis=1, bitorder="little")
    out.view("u1").reshape(-1, 8)[:, :packed.shape[1]] = packed
    return out


def ordinal_index(x):
    """Build an inverted file over disjoint pair comparisons, with ties as wildcards."""
    n, width = x.shape
    patterns = np.empty((n, 4), dtype=np.uint64)
    for lag in (1, 2):
        left, right = x[:, :-lag], x[:, lag:]
        patterns[:, 2*lag - 2] = _pack(right > left)
        patterns[:, 2*lag - 1] = _pack(right != left)

    # A tie can occur on either side of the tree. Shrink the key globally for
    # heavily tied inputs instead of silently dropping an assignment or a row.
    k = min(width // 2, 23, (n - 1).bit_length() + 3)
    while True:
        a = x[:, width-1:0:-2][:, :k]
        b = x[:, width-2::-2][:, :k]
        wild = a == b
        counts = 1 << wild.sum(axis=1)
        if counts.sum() <= 6*n and counts.max() <= 1024:
            break
        k -= 1
    ids = np.repeat(np.arange(n, dtype=np.uint32), counts)
    choices = np.arange(len(ids), dtype=np.uint32)
    choices -= np.repeat(counts.cumsum(dtype=np.uint32) - counts.astype(np.uint32), counts)
    keys = np.zeros(len(ids), dtype=np.uint32)
    for j in range(k):
        tie = wild[:, j][ids]
        bit = np.where(tie, choices & 1, (a[:, j] > b[:, j])[ids])
        keys |= bit.astype(np.uint32) << j
        choices >>= tie.astype(np.uint32)
    bounds = np.empty(2**k + 1, dtype=np.uint32)
    bounds[0] = 0
    np.cumsum(np.bincount(keys, minlength=2**k), out=bounds[1:])
    return bounds, ids[np.argsort(keys, kind="stable")], patterns


def _positions(rows, size):
    """Original flat indices of nonconstant windows, including any variable tail."""
    starts = rows.shape[1] - size + 1
    if starts == 1:
        return np.flatnonzero(rows.min(axis=1) != rows.max(axis=1))
    # Count unequal adjacent pairs inside each window without expanding the matrix.
    changes = np.cumsum(rows[:, 1:] != rows[:, :-1], axis=1)
    keep = np.empty((len(rows), starts), dtype=bool)
    keep[:, 0] = changes[:, size-2] != 0
    keep[:, 1:] = changes[:, size-1:] != changes[:, :starts-1]
    return np.flatnonzero(keep)


def run(rows, start, stop, *, offsets=1, decimals=2, cap=None, window=None,
        batch=262144, capacity=65536):
    """Probe RNG offsets [0, offsets) for each seed. Optionally index all paper windows."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.dtype.kind not in "fiu" or not len(rows):
        raise ValueError("expected a nonempty real matrix")
    size = rows.shape[1] if window is None else window
    for value in (start, stop, offsets, decimals, size, batch, capacity):
        if not isinstance(value, (int, np.integer)):
            raise ValueError("seed bounds, sizes and decimal precision must be integers")
    start, stop, offsets, decimals, size, batch, capacity = map(
        int, (start, stop, offsets, decimals, size, batch, capacity))
    if not 0 <= start < stop <= 2**32 or not 1 <= offsets <= 2**24:
        raise ValueError("invalid seed or offset range")
    if not 0 <= decimals <= 9 or batch < 1 or not 1 <= capacity < 2**29:
        raise ValueError("invalid precision, GPU batch size or output capacity")
    if not 8 <= size <= rows.shape[1]:
        raise ValueError("each window needs at least 8 observations and must fit in a row")
    width = min(size, 64)
    check = min(width, 12)
    starts = rows.shape[1] - size + 1
    n = len(rows) * starts
    if n > (2**32 - 1) // 6:
        raise ValueError("split the input matrix into smaller batches")
    if rows.dtype.kind == "f" and rows.dtype.itemsize < 8:
        # Widen decimal values such as float32(1.23) to their float64 grid points.
        grid = np.round(rows.astype(np.float64), decimals)
        if not np.array_equal(grid.astype(rows.dtype), rows):
            raise ValueError("input must be on the specified decimal grid")
        rows = grid
    rows = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(rows).all() or not np.array_equal(rows, np.round(rows, decimals)):
        raise ValueError("input must be finite and on the specified decimal grid")
    if cap is not None and (not np.isfinite(cap) or np.round(cap, decimals) != cap or rows.max() > cap):
        raise ValueError("cap must be on the decimal grid and bound every observation")
    scale = 10**decimals
    if max(abs(rows.min()), abs(rows.max()), abs(cap or 0)) * scale >= 2**31 - 1:
        raise ValueError("scaled observations must fit signed 32-bit ticks")
    top = np.int32(round(cap * scale) if cap is not None else 2**31 - 1)
    positions = _positions(rows, size)
    stats = dict(seeds=stop-start, offsets=offsets, windows=n, skipped_constant=n-len(positions))
    if not len(positions):
        return dict(**stats, device=None, index_bytes=0, entries=0, build_seconds=0.,
                    probe_seconds=0., replay_seconds=0., candidates=0, verified=[])
    if starts == 1 and len(positions) == n:
        x = rows[:, :width]
    else:
        view = np.lib.stride_tricks.sliding_window_view(rows, width, axis=1)
        x = view[positions // starts, positions % starts]

    import pyopencl as cl

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    if not queue.device.double_fp_config:
        raise RuntimeError("select an OpenCL device with fp64 via PYOPENCL_CTX")
    program = build_program(ctx)
    draw, slide = program.draw_normals, program.slide
    length = offsets + width - 1
    batch = min(stop-start, batch, max(1, 2**25 // length), 2**18)
    rw = cl.mem_flags.READ_WRITE
    state = cl.Buffer(ctx, rw, 624 * 4 * batch)
    draws = cl.Buffer(ctx, rw, 8 * batch * length)
    result = np.empty(2 + 3 * capacity, dtype=np.uint32)
    output = cl.Buffer(ctx, rw, result.nbytes)
    cl.enqueue_fill_buffer(queue, output, np.uint32(0), 0, 8)
    t0 = perf_counter()
    bounds, ids, patterns = ordinal_index(x)
    ticks = np.rint(x[:, :check] * scale).astype(np.int32)
    index = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                       hostbuf=np.ascontiguousarray(a)) for a in (bounds, ids, patterns, ticks)]
    queue.finish()
    t1 = perf_counter()

    for first in range(start, stop, batch):
        g = (min(batch, stop-first),)
        draw(queue, g, None, np.uint32(first), np.uint32(length), state, draws)
        slide(queue, g, None, np.uint32(first), np.uint32(length), np.uint32(width),
              np.uint32(len(bounds)-2), draws, *index, np.uint32(check), top,
              output, np.uint32(capacity))
    queue.finish()
    t2 = perf_counter()
    cl.enqueue_copy(queue, result, output)
    hits, flags = map(int, result[:2])
    if flags or hits > capacity:
        raise RuntimeError("candidate capacity exceeded, split the scan or increase --capacity")

    verified = []
    candidates = sorted(result[2:2+3*hits].reshape(-1, 3).tolist())
    for seed, group in groupby(candidates, key=itemgetter(0)):
        matches = list(group)
        draws = np.random.RandomState(seed).randn(matches[-1][1] + size)
        for _, offset, position in matches:
            row, column = divmod(int(positions[position]), starts)
            fit = fit_rounded(draws[offset:offset+size], rows[row, column:column+size], decimals, cap)
            if fit is not None:
                verified.append(dict(seed=seed, rng_offset=offset, row=row, column=column,
                                     length=size, intercept=fit[0], slope=fit[1]))
    return dict(device=queue.device.name, **stats,
                index_bytes=sum(buf.size for buf in index), entries=len(ids),
                build_seconds=t1-t0, probe_seconds=t2-t1, replay_seconds=perf_counter()-t2,
                candidates=hits, verified=verified)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="numeric .npy matrix, sequences in rows")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=65536)
    p.add_argument("--offsets", type=int, default=256, help="number of RNG start positions")
    p.add_argument("--window", type=int, help="match blocks of this length anywhere in a row")
    p.add_argument("--decimals", type=int, default=2)
    p.add_argument("--cap", type=float)
    p.add_argument("--batch", type=int, default=262144)
    p.add_argument("--capacity", type=int, default=65536)
    args = vars(p.parse_args())
    try:
        rows = np.load(args.pop("input"), mmap_mode="r", allow_pickle=False)
        if not isinstance(rows, np.ndarray):
            rows.close()
            p.error("expected a single .npy array")
        print(json.dumps(run(rows, **args), indent=2))
    except (ValueError, OSError, ImportError, RuntimeError, EOFError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
