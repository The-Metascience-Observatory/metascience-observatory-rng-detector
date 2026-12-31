# Strided lookup for rounded NumPy observations

This standalone benchmark follows the [rounded window experiment](rounded_windows.md).
For a row-major draw of shape (n, k), column j takes draws j, j+k, j+2k, ...
even when the other columns are missing. The probe indexes each observed
prefix in both directions. It scans starts in [0, offsets) for strides 1–8,
reusing draws across all starts. A tie in the observations permits either
order of the underlying draws. Dense buckets can use eight extra comparisons.

The CPU refits the entire row against the original NumPy stream. It tries
a + b z and exp(a + b z) with either sign of b. For exponentials, take
logs of the rounding interval endpoints, allowing a zero observation to
have an unbounded lower endpoint. Every rounded observation must agree on
replay. The tail participates in fitting. For data off the 0–9 decimal
grids, a full-precision fit allows absolute error of 1e-10 times the range.
Half-tick boundaries, variable precision and ill-conditioned fits can cause
misses. An order hit alone carries no evidence tier. Trying more models and
strides increases the number of comparisons.

## Reproduce

Install the project, pytest, pytest-xdist and pyopencl with an fp64-capable
OpenCL device. Save one finite series per row in a real 2D NumPy file.
Each prefix must be nonconstant. Split the scan if the candidate buffer fills.

```python
import numpy as np
z = np.random.RandomState(42).randn(60, 8)
x = np.round(6.2 - 0.9*z[:, 7], 2)
y = np.round(np.exp(0.1 + 1.1*z[:, 0]), 2)
bad = x.copy()
bad[-1] = round(float(bad[-1]) + 0.01, 2)
np.save("example.npy", np.stack([x, y, bad]))
```

```bash
python benchmark/strided_probe.py example.npy --stop 65536 --offsets 8
python -m pytest -n 0 -q tests/test_monotone_fit.py tests/test_strided_probe.py
```

Expect seed 42, stride 8 at offsets 7 and 0 for the two originals. The
third row shares the first prefix and fails full replay. The CLI times
indexing, probing (excluding compilation) and CPU replay separately.
For custom streams pass a matrix of draws to probe and supply the matching
draw(index, length) callback to verify. For narrow floats the replay first
looks for a decimal grid that round-trips through the original dtype.

## Published log-normal example

[Blacklight](https://blacklight.science/posts/papers-report-rng-data/recipes/PMC12343786/)
previously identified the 84 control values in
[Figure 8B](https://doi.org/10.1038/s41467-025-62433-2). Save the
[source workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-62433-2/MediaObjects/41467_2025_62433_MOESM4_ESM.xlsx)
as source.xlsx. Its SHA-256 is
`d9f68bd224854d53b107c0003568096cde990c02446b6b1047156f5c864d9ca8`.

```python
import numpy as np
import openpyxl
book = openpyxl.load_workbook("source.xlsx", read_only=True, data_only=True)
y = np.array([r[7] for r in list(book["figure 8"].values)[2:86]], float)
bad = y.copy()
bad[-1] = round(float(bad[-1]) + 0.01, 9)
np.save("rsdr.npy", np.vstack([y, bad]))
```

```bash
python benchmark/strided_probe.py rsdr.npy --stop 256 --offsets 8 --exp-significant 10
```

This explicitly selects at most ten significant digits and nine decimal
places for exponentials. Replay determines the precision from each predicted
magnitude. A CPU enumeration of this range found both 32-point prefixes at
seed 42, offset 0, stride 1. Only the original passed all 84 points, with
a and b close to log(2) times 2.47 and 2.8. This is a positive control
for the rounding model. The planted matrix exercises non-unit strides.
