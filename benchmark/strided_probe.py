"""Experimental order-only GPU lookup for numeric series at fixed strides."""

from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .rounded_windows import ordinal_index
    from .monotone_fit import fit_monotone
else:
    from rounded_windows import ordinal_index
    from monotone_fit import fit_monotone


def _orders(x):
    order = np.argsort(x, axis=1).astype(np.uint8)
    obs = np.take_along_axis(x, order, axis=1)
    order[:, 1:] |= (obs[:, 1:] > obs[:, :-1]).astype(np.uint8) << 7
    return order


def _split_dense(bounds, ids, patterns):
    """Split crowded buckets by 8 comparisons not used in the primary key.

    The primary key uses bits 0, 2, 4, ... of the lag-one signature. Use
    bits 1, 3, ..., 15 here. A reported tie still admits both choices.
    """
    extra = np.zeros(len(bounds) - 1, dtype=np.uint32)
    tables = [bounds]
    members = [ids]
    end = len(ids)
    for k in np.flatnonzero(np.diff(bounds) > 256):
        original = ids[bounds[k]:bounds[k+1]]
        if end + len(original) * 256 >= 2**32:
            continue
        keys = np.zeros(len(original), dtype=np.uint32)
        expanded = original
        for j in range(8):
            bit = 2*j + 1
            ties = (patterns[expanded, 1] >> bit) & 1 == 0
            keys |= ((patterns[expanded, 0] >> bit) & 1).astype(np.uint32) << j
            if ties.any():
                expanded = np.concatenate((expanded, expanded[ties]))
                keys = np.concatenate((keys, keys[ties] | (1 << j)))
            if len(expanded) > len(original) * 8:
                break
        else:
            if np.bincount(keys).max() >= len(original):
                continue
            extra[k] = len(bounds) + 257 * (len(tables) - 1)
            counts = np.bincount(keys, minlength=256)
            tables.append((end + np.r_[0, counts.cumsum()]).astype(np.uint32))
            members.append(expanded[np.argsort(keys, kind="stable")])
            end += len(expanded)
    return np.concatenate(tables), extra, np.concatenate(members)


def probe(rows, start, stop, *, width=32, offsets=8, strides=range(1, 9),
          streams=None, batch=131072, capacity=65536):
    """Return proposed (seed or stream index, offset, stride, row, sign) tuples.

    Supply a matrix of normal draws for a custom set of seeds and pass the
    half-open row index interval as start, stop. Otherwise generate scalar
    NumPy RandomState normal streams in batches on the GPU.
    """
    sizes = (start, stop, width, offsets, batch, capacity)
    if not all(isinstance(v, (int, np.integer)) for v in sizes):
        raise ValueError("seed bounds, sizes and capacity must be integers")
    start, stop, width, offsets, batch, capacity = map(int, sizes)
    strides = tuple(sorted(set(strides)))
    if not strides or not all(isinstance(s, int) and 1 <= s <= 64 for s in strides):
        raise ValueError("each stride must be 1..64")
    if not 0 <= start < stop <= 2**32 or not 1 <= offsets <= 2**20:
        raise ValueError("invalid range")
    if not 8 <= width <= 64 or batch < 1 or not 1 <= capacity <= 2**28:
        raise ValueError("invalid width, batch size or candidate capacity")
    length = offsets + (width - 1) * max(strides)
    if streams is not None and (streams.ndim != 2 or len(streams) < stop
                                or streams.shape[1] < length):
        raise ValueError("stream matrix too small for requested search")
    x = np.asarray([v[:width] for v in rows], dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != width or not 0 < len(x) < 2**28
            or not np.isfinite(x).all() or (np.ptp(x, axis=1) == 0).any()):
        raise ValueError("expected nonconstant, finite prefixes of the requested width")

    import pyopencl as cl

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    if not queue.device.double_fp_config:
        raise RuntimeError("requires OpenCL double precision")
    files = ("reverse_prefix.cl", "normal_stream.cl", "strided_probe.cl")
    program = cl.Program(ctx, "\n".join(Path(__file__).with_name(f).read_text("utf8")
                                       for f in files)).build()
    generate, scan = program.draw_normals, program.strided
    t0 = perf_counter()
    tasks = np.array([(s, r) for s in strides for r in range(min(s, offsets))], dtype=np.uint32)
    signed = np.vstack((x, -x))
    bounds, ids, patterns = ordinal_index(signed)
    mask = len(bounds) - 2
    bounds, extra, ids = _split_dense(bounds, ids, patterns)
    arrays = [tasks, bounds, extra, ids, patterns, _orders(signed)]
    taskbuf, *index = [cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                 hostbuf=np.ascontiguousarray(a)) for a in arrays]
    flags = cl.mem_flags.READ_WRITE
    batch = min(batch, stop - start, 2**25 // length)
    if streams is None:
        state = cl.Buffer(ctx, flags, batch * 624 * 4)
    draws = cl.Buffer(ctx, flags, batch * length * 8)
    result = np.empty(2 + 4 * capacity, dtype=np.uint32)
    out = cl.Buffer(ctx, flags, result.nbytes)
    cl.enqueue_fill_buffer(queue, out, np.uint32(0), 0, 8)
    queue.finish()
    t1 = perf_counter()
    for first in range(start, stop, batch):
        n = min(stop-first, batch)
        if streams is None:
            generate(queue, (n,), None, np.uint32(first), np.uint32(length), state, draws)
        else:
            chunk = np.ascontiguousarray(streams[first:first+n, :length].T, dtype=np.float64)
            if not np.isfinite(chunk).all():
                raise ValueError("nonfinite input stream")
            cl.enqueue_copy(queue, draws, chunk)
        scan(queue, (n, len(tasks)), None, np.uint32(first), np.uint32(width),
             np.uint32(offsets), np.uint32(mask), taskbuf, draws, *index,
             out, np.uint32(capacity))
    queue.finish()
    t2 = perf_counter()
    cl.enqueue_copy(queue, result, out)
    count = int(result[0])
    if result[1] or count > capacity:
        raise RuntimeError("candidate capacity exceeded, split the scan")
    hits = sorted((seed, off, stride, row % len(x), 1 if row < len(x) else -1)
                  for seed, off, stride, row in result[2:2+4*count].reshape(-1, 4).tolist())
    return dict(width=width, offsets=offsets, strides=strides, rows=len(rows),
                seeds=stop-start, device=queue.device.name, index_bytes=sum(a.size for a in index),
                build_seconds=t1-t0, probe_seconds=t2-t1, candidates=hits)


def verify(rows, candidates, draw=None, *, exp_significant=None):
    """Fit each candidate across the entire row, including data beyond the GPU prefix.

    Pass draw(stream_index, n) for a custom generator. Precision is inferred
    from the entire row by checking decimal grids from zero to nine places.
    Optionally cap significant digits for exponentials, with a maximum of
    nine decimal places. This must be selected before replay.
    """
    if draw is None:
        def draw(seed, n):
            return np.random.RandomState(seed).randn(n)
    for seed, off, stride, row, sign in candidates:
        raw = np.asarray(rows[row])
        y = np.asarray(raw, dtype=np.float64)
        if raw.dtype.kind == "f" and raw.itemsize < 8:
            for d in range(10):
                grid = np.round(y, d)
                if np.array_equal(grid.astype(raw.dtype), raw):
                    y = grid
                    break
        n = off + (len(y) - 1) * stride + 1
        z = draw(seed, n)[off:n:stride]
        decimals = next((d for d in range(10) if np.array_equal(y, np.round(y, d))), None)
        for model in ("affine", "exp"):
            digits = exp_significant if model == "exp" else None
            precision = 9 if digits is not None else decimals
            fit = fit_monotone(z, y, precision, sign, model, significant=digits)
            if fit is not None:
                yield dict(seed=seed, offset=off, stride=stride, row=row, sign=sign,
                           model=model, a=fit[0], b=fit[1], decimals=precision,
                           significant=digits, n=len(y))


def main():
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path, help="2D .npy array with one sequence per row")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=65536)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--offsets", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--exp-significant", type=int, choices=range(1, 16))
    args = ap.parse_args()
    rows = np.load(args.path, allow_pickle=False)
    if rows.ndim != 2 or rows.dtype.kind not in "fiu" or not np.isfinite(rows).all():
        ap.error("expected a finite real matrix")
    result = probe(rows, args.start, args.stop, width=args.width,
                   offsets=args.offsets, batch=args.batch)
    candidates = result.pop("candidates")
    t0 = perf_counter()
    result["verified"] = list(verify(rows, candidates, exp_significant=args.exp_significant))
    result["replay_seconds"] = perf_counter() - t0
    result["candidates"] = len(candidates)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
