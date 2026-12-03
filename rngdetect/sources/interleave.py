"""Row-major sequences from a block of adjacent table columns.

NumPy and Python fill a matrix row by row: `np.random.normal(size=(1000, 3))` puts draws 0, 1, 2 in the
first row, 3, 4, 5 in the second, so each column on its own is every third draw and matches no stream.
(MATLAB and R fill column by column, so their columns are already consecutive draws.) Reading a block of
adjacent columns row by row restores the draw order.

`blocks(num)` gives, for a numeric matrix (rows x columns, NaN where a cell is not a number), the
column ranges worth reading this way and the values in row-major order:
- every contiguous block of 2..MAX_WIDTH columns starting in the first MAX_START columns;
- the full width, when it is wider than MAX_WIDTH;
using the first run of rows in which every cell of the block is a number (at most MAX_ROWS rows, and at least
MIN_ROWS). Blocks whose values are all equal or where one column is constant are skipped (an index or a
label column next to data breaks the draw order anyway, and a match then needs the narrower block).
"""

from __future__ import annotations

import numpy as np

from .. import config

MAX_WIDTH = 8
MAX_START = 12
MAX_ROWS = 500           # a generated matrix matches from its first rows
MIN_ROWS = 4


def blocks(num: np.ndarray):
    """Yield (first column, last column (inclusive), first row, row-major values)."""
    num = np.asarray(num, dtype=np.float64)
    if num.ndim != 2 or num.shape[1] < 2 or num.shape[0] < MIN_ROWS:
        return
    ncol = num.shape[1]
    finite = np.isfinite(num)
    spans = [(a, a + w - 1) for a in range(min(ncol, MAX_START)) for w in range(2, MAX_WIDTH + 1) if a + w <= ncol]
    if ncol > MAX_WIDTH:
        spans.append((0, ncol - 1))
    for a, b in spans:
        ok = finite[:, a:b + 1].all(axis=1)
        if not ok.any():
            continue
        i0 = int(np.argmax(ok))                          # first all-number row (after any header rows)
        stop = np.flatnonzero(~ok[i0:])
        i1 = i0 + (int(stop[0]) if len(stop) else len(ok) - i0)
        i1 = min(i1, i0 + MAX_ROWS)
        if i1 - i0 < MIN_ROWS:
            continue
        sub = num[i0:i1, a:b + 1]
        if (np.ptp(sub, axis=0) <= 0).any():
            continue
        vals = sub.reshape(-1)
        if len(vals) < config.MIN_POINTS:
            continue
        yield a, b, i0, vals
