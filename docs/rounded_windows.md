# Reverse lookup for rounded, contiguous normal draws

This optional benchmark extends the [prefix experiment](reverse_prefix.md).
It searches for windows that a scalar-seeded NumPy `RandomState` can reproduce
after a positive affine transform and rounding. Both the first draw used and
the start of the block in the observations can be unknown. It does not change
the detector, compute evidence tiers or correct for multiple comparisons.

## Quick check

Use Python 3.10+, NumPy, SciPy, PyOpenCL and a double-precision OpenCL device.
Set `PYOPENCL_CTX` to choose a device if necessary. From the repository root,
prepare a small test input with ties, clipped values and unrelated padding.

```python
import numpy as np

z = np.random.RandomState(42).randn(1563 + 256)[1563:]
block = np.minimum(np.round(99.943192 + 0.0625 * z, 2), 100.1)
data = np.pad(block, (7, 8), constant_values=99.86)
np.save("example.npy", data[None, :])
```

```bash
python -m pip install pyopencl
python benchmark/rounded_windows.py example.npy --stop 1024 --offsets 16000 --window 256 --decimals 2 --cap 100.1
python -m pytest -n 0 -q tests/test_rounded_fit.py tests/test_rounded_windows.py
```

Expect one verified match at seed 42, RNG offset 1563, row 0, column 7.
The fit reports one compatible intercept and slope. Several choices may give
exactly the same rounded values.

- Input is a numeric 2D `.npy` array with one sequence per row. Use float64 on
  the reported decimal grid. All values must be finite. Decimal precision is
  0 to 9 places and scaled values must fit below 2³¹ − 1 in magnitude.
- `--start` is inclusive and `--stop` exclusive. A full run goes from 0 to
  4294967296. The default stop is 65536. `--offsets N` checks positions 0
  through N − 1 in **normal draws**, including odd starts. The CLI default is
  256. The Python function defaults to one start.
- Omit `--window` to require a match across each entire row. Otherwise index
  every consecutive block of that length (at least 8). `column` and
  `rng_offset` are both zero-based. Flat blocks are counted and skipped.
- Omit `--cap` unless a known upper limit is part of the transformation.
  The model uses `np.round(a + b*z, decimals)` with b > 0, followed by an
  optional `np.minimum` at the specified limit.
- The output buffer holds `--capacity` candidates. Overflow raises an error.
  Split the seed range or increase capacity. Reduce `--batch` to decrease
  scratch memory. Splitting observations by rows reduces the index size.

## How it works

1. Build a table keyed by disjoint adjacent comparisons from the first
   min(64, window length) values of each observed block. A tie goes in both
   buckets. Shorten the key if the total would exceed six entries per window
   on average or 1024 for any one window.
2. Generate a batch of streams and roll comparisons one position at a time.
   A change of scale and rounding cannot invert unequal observations. Compare
   the relative order at distances 1 and 2, ignoring tied observations.
   For the first 12 points (or fewer for shorter blocks), intersect necessary
   bounds on the slope. In decimal ticks, the difference between two rounding
   errors is at most one. A capped value has no upper bound.
3. Regenerate candidates in NumPy. For each plateau in order of increasing
   draw, the first and last points determine its constraints. Solve a small
   linear program to maximize the distance to the rounding boundaries. Accept
   only if the fitted parameters reproduce **every** value of the requested
   window exactly. Reuse draws across candidates from the same seed.

`index_bytes` covers bucket boundaries, member IDs, order masks and tick
values. It excludes host arrays and temporary device buffers. For batch size B,
the device uses another 624 × 4 × B bytes for state and
8 × B × (offsets + prefix length − 1) bytes for draws. The default limits are
262144 lanes and 2²⁵ buffered doubles. No per-seed table persists between
batches. `build_seconds` covers building the table and uploading it after
input validation and window extraction. `probe_seconds` includes generating
and probing, excluding compilation. `replay_seconds` includes output transfer
and verification.

## Example measurements

On an RTX 4080 SUPER, one run used the 12005 values in column D of the
[Fig. 5a source data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-08465-y/MediaObjects/41586_2024_8465_MOESM5_ESM.xlsx).
The [published reproduction](https://blacklight.science/posts/papers-report-rng-data/recipes/Ns41586-024-08465-y/)
specifies two decimal places and a cap of 100.1. Only these two settings
were supplied to the fit. A synthetic equivalent for reproducing the run is
below. The source workbook is not bundled.

```python
import numpy as np

def series(seed, offset=0):
    z = np.random.RandomState(seed).randn(offset + 12005)[offset:]
    return np.minimum(np.round(99.943192 + 0.0625 * z, 2), 100.1)

y = series(42)
changed = y.copy()
changed[-1] -= 0.01
np.save("four.npy", np.stack([y, changed, series(2**32-1, 31), series(1738741559, 17)]))
```

```bash
python benchmark/rounded_windows.py four.npy --stop 4294967296 --offsets 32 --cap 100.1
```

The GPU probe took 97.98 s for 2³² seeds × 32 starts against these four
rows. It proposed four candidates. Full replay found (42, 0) for the source
column and both planted pairs. It rejected the copy changed in the last
position. A separate run testing 2²⁰ seeds × 16000 starts recovered a
planted 12005-point series at seed 31321 and offset 15639 in 29.03 s of
GPU time. That run indexed the source column, a copy rotated left by 1563
positions, and the planted series. Only the source and planted series passed.

Short matches were common. For the same source column, these are the numbers
of compatible (seed, offset) pairs after fitting the first n values across
all 2³² seeds. Each longer prefix was checked by refitting surviving candidates.

| Values | Offset 0 | Offsets 0–31 |
| ---: | ---: | ---: |
| 8 | 178 | 5742 |
| 9 | 8 | 211 |
| 10 | 1 | 21 |
| 11 | 1 | 3 |
| 12 | 1 | 1 |

An independent 12-point scan over the same 32 offsets returned only (42, 0).
To check both sliding windows on a larger index, the following run planted
four blocks in 100000 rows and indexed 1700000 overlapping windows.

```python
from benchmark.rounded_windows import run

rng = np.random.default_rng(935)
rows = np.minimum(np.round(99.94 + 0.0625 * rng.standard_normal((100000, 80)), 2), 100.1)
for i, j, seed, offset in [(0, 0, 42, 0), (123, 3, 90211, 5),
                            (3996, 15, 315, 77), (99999, 16, 2**20 - 1, 255)]:
    rows[i, j:j+64] = series(seed, offset)[:64]
report = run(rows, 0, 2**20, offsets=256, window=64, cap=100.1)
print(report)
```

The index occupied 188319328 bytes. Building it took 2.99 s, probing took
0.31 s and CPU replay took 0.006 s. All four planted blocks passed replay
and the other four candidates failed.

These counts depend on the observations, precision, transformation and search
space. They do not establish a general minimum length. Many ties can make the
index less selective, particularly if the first 64 values are flat but the
tail varies. A solution right on a half-tick boundary can be missed because
of floating-point differences or ties-to-even. This benchmark does not handle
missing values, interleaved distributions or a changing scale.
