# Reverse prefix lookup benchmark

For a fixed collection of ordered sequences, how much does it cost to test a large
range of seeds? This experiment for [#9](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/issues/9)
stores one key per observed row on the device. Each GPU work item draws eight
values from one seed, looks up the key and discards the draws. Adding seeds
increases the work without increasing the index size.

## Run

Use Python 3.10+, NumPy and a driver with OpenCL 1.2 and double precision.
PyOpenCL is optional for the detector. Set `PYOPENCL_CTX` to select a device on
machines with multiple OpenCL platforms.

```bash
python -m pip install pyopencl
python benchmark/reverse_prefix.py
python benchmark/reverse_prefix.py --rows 23600000 --stop 4294967296
```

The first run checks 200,000 synthetic rows against seeds in [0, 2²⁰).
Expect verified pairs `[0, 0]`, `[42, 1]` and `[188456, 2]` in
`[seed, zero-based row]` order. The second run checks all 2³² seeds.
Rows 3 and 4 then match seeds 1744137261 and 2147483647. Row 5 is a
deliberate miss after rounding to two decimals. The remaining rows are
independent standard normal draws from NumPy's default generator.

To try extracted sequences, supply a numeric `.npy` matrix, one sequence
per row, with at least eight columns. Use full-precision float64 data.
Even conversion to float32 can exceed the replay tolerance. To check one day of
second-resolution timestamps starting at midnight UTC on 2025-01-01:

```bash
python benchmark/reverse_prefix.py --input rows.npy --start 1735689600 --stop 1735776000
```

The interval is half-open. Reduce `--batch` to shorten each GPU dispatch.
If the output fills, the run fails explicitly. Increase `--capacity` or
split the seed interval. Repeated prefixes can produce many candidates.

## What the numbers mean

- `index_bytes` counts the 8-byte key and 4-byte chain link per row plus
  4 bytes per bucket (row count rounded up to a power of two). For 23.6 million
  rows this is 417,417,728 bytes. Allow additional space for the transfer buffer,
  output and OpenCL runtime.
- `build_seconds` includes generating or reading rows, transfer and indexing.
  `probe_seconds` covers dispatch through queue completion. Both exclude
  compilation and CPU verification.
- `candidates` have identical packed keys. Each key scales the first eight
  values to [0, 255] using their minimum and maximum and rounds to the nearest
  byte. Constant or nonfinite prefixes are skipped. Duplicate keys retain all
  row IDs.
- `verified` pairs also agree after replaying the **entire row** in NumPy
  and scaling each sequence to [0, 1] (maximum absolute difference below
  1e-9). The synthetic benchmark only has eight values per row.

## Scope

For rounded measurements and unknown starting positions, see the separate
[rounded window benchmark](rounded_windows.md).

This covers positive scaling and translation of the **first** eight normal
draws from scalar-seeded `np.random.RandomState`. Earlier draws, a reversed
axis, quantization boundaries and rounding can cause misses. The benchmark
doesn't search other offsets or distributions. Its GPU kernel uses two cursors
into the first MT19937 block. If rejection sampling exhausts the supported
prefix, the scan reports an error and stops.

These pairs are for performance and correctness checks only. The benchmark
doesn't assign evidence tiers or account for multiple testing. A corpus screen
would need the [evidence rule](method.md), including the full seed range,
and validation on real columns with different precisions and starting offsets.
The regular `rngdetect` commands are unchanged.
