"""Pairs of spreadsheet columns where one is the other plus, or times, generated noise.

`replicate_2 = replicate_1 + np.random.normal(0, 0.5, n)` is not an affine image of the draws, whatever
the shape of replicate_1, so no column matches on its own. The row-by-row difference is, and so is the
ratio for `y = x * uniform(a, b)` or `y = x * (1 + 0.05 * z)`. This module picks the
pairs worth testing and gives the difference or ratio as one more ordered sequence (axis 'column-pair')
for the ordinary matchers. The base column is taken as printed: noise added to a base that was rounded
afterwards matches only within that rounding.

Which pairs. Inside a group of adjacent numeric columns: all pairs up to ALL_PAIRS_MAX columns, else
each column with the next two and with the group's first. A pair is dropped unless subtracting (dividing)
removes variation: if B = A + noise then var(B - A) < var(B), while for unrelated columns it is
var(A) + var(B). Constant differences and ratios (copies, unit conversions) are dropped too.

Not covered: two columns that share a baseline and each have their own noise (the difference of two
stream windows), and noise rounded so hard that a few whole numbers are left.
"""

from __future__ import annotations

import re

import numpy as np

from .. import config

AXIS = "column-pair"
ALL_PAIRS_MAX = 8            # groups up to this many columns: every pair
PAIRS_PER_FILE = 2_000       # pairs of columns looked at per file
MIN_DISTINCT = 6             # distinct differences or ratios a pair must have
SURE = 4.0                   # standard errors by which one column must vary more to be taken as the noisy one
_LABEL = re.compile(r"col (\d+) (minus|over) col (\d+)")


def is_pair(label) -> bool:
    return isinstance(label, str) and _LABEL.fullmatch(label) is not None


def parse(label: str) -> tuple[int, str, int]:
    """('col 4 minus col 3') -> (3, 'minus', 2): 0-based noisy column, operation, 0-based base column."""
    m = _LABEL.fullmatch(label)
    if m is None:
        raise ValueError(f"not a column pair: {label!r}")
    return int(m.group(1)) - 1, m.group(2), int(m.group(3)) - 1


def rows_used(noisy: np.ndarray, base: np.ndarray, op: str) -> np.ndarray:
    ok = np.isfinite(noisy) & np.isfinite(base)
    return np.flatnonzero(ok & (base != 0) if op == "over" else ok)


def combine(noisy: np.ndarray, base: np.ndarray, op: str) -> np.ndarray:
    """Values of the pair over `rows_used`. Differences are cleaned of floating-point dust, so
    85.28 - 85.03 is 0.25."""
    if op == "over":
        return noisy / base
    d = noisy - base
    return np.round(d, 12) if np.abs(d).max(initial=0.0) < 1e3 else d


def _groups(eligible: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for j in eligible:
        if out and j == out[-1][-1] + 1:
            out[-1].append(j)
        else:
            out.append([j])
    return out


def candidate_pairs(eligible: list[int]) -> list[tuple[int, int]]:
    """(left column, right column) to look at, among the eligible column numbers in sheet order."""
    out = []
    for g in _groups(eligible):
        if len(g) <= ALL_PAIRS_MAX:
            out.extend((g[i], g[k]) for i in range(len(g)) for k in range(i + 1, len(g)))
        else:
            for k in range(1, len(g)):
                out.extend((g[i], g[k]) for i in sorted({0, k - 1, max(0, k - 2)}))
    return out


def _noisy_first(x: np.ndarray, y: np.ndarray, r: np.ndarray) -> list[bool]:
    """Which of x, y is base + noise: [True] for y, [False] for x, both when the spreads are too close
    to tell. r = y - x. var(y) - var(x) = var(r) + 2 cov(x, r), and that covariance is ~0 only within its
    sampling error."""
    diff = float(np.var(y) - np.var(x))
    err = 2.0 * float(np.std(r)) * min(float(np.std(x)), float(np.std(y))) / np.sqrt(len(x))
    if diff > SURE * err:
        return [True]
    if diff < -SURE * err:
        return [False]
    return [True, False]


def sequences(num: np.ndarray, eligible: list[int], decimals, max_pairs: int = PAIRS_PER_FILE):
    """Yield (noisy column, operation, base column, values, precision). `decimals` gives the decimals a
    column is written with: a function of its values, or a dict by column number. `max_pairs` limits the pairs looked at."""
    dec: dict[int, int] = dict(decimals) if isinstance(decimals, dict) else {}
    for a, b in candidate_pairs(eligible)[:max_pairs]:
        rows = rows_used(num[:, a], num[:, b], "minus")
        if len(rows) < config.MIN_POINTS:
            continue
        x, y = num[rows, a], num[rows, b]
        vx, vy = float(np.var(x)), float(np.var(y))
        if not (np.isfinite(vx) and np.isfinite(vy)) or vx <= 0 or vy <= 0:
            continue
        for j in (a, b):
            if j not in dec:
                dec[j] = decimals(num[np.isfinite(num[:, j]), j])
        prec = {j: 0.5 * 10.0 ** -dec[j] for j in (a, b)}
        d = combine(y, x, "minus")
        if float(np.var(d)) < max(vx, vy) and np.ptp(d) > 4 * max(prec.values()) and len(np.unique(d)) >= MIN_DISTINCT:
            # The sign is absorbed by the fit, so one order is enough. The error is the noisy column's
            # rounding; when the two are written with different decimals, either may be the noisy one.
            for p in sorted(set(prec.values())):
                yield b, "minus", a, d, p
        keep = (x != 0) & (y != 0)
        if keep.sum() < config.MIN_POINTS or (x[keep] * y[keep] < 0).any():
            continue
        lx, ly = np.log(np.abs(x[keep])), np.log(np.abs(y[keep]))
        lr = ly - lx
        if float(np.var(lr)) >= max(float(np.var(lx)), float(np.var(ly))):
            continue
        for right_noisy in _noisy_first(lx, ly, lr):
            n, m = (b, a) if right_noisy else (a, b)
            rr = rows_used(num[:, n], num[:, m], "over")
            top, base = num[rr, n], num[rr, m]
            v = combine(top, base, "over")
            p = prec[n] / float(np.abs(base).min())
            if np.isfinite(v).all() and np.ptp(v) > 4 * p + 1e-9 * float(np.abs(v).max()) and len(np.unique(v)) >= MIN_DISTINCT:
                yield n, "over", m, v, p


def drop_explained(hits: list) -> list:
    """`hits` (Hit objects or their dicts) without the pair hits another hit already explains: one of
    the pair's columns matched the same generator and seed by itself at least as strongly (a column of draws
    minus a nearly constant one is still those draws; a short flat stretch of base + noise that matches on
    its own does not count), or the same two columns matched it better over the same rows: with
    small noise the ratio R2 / R1 is close to the draws too when R2 - R1 is exactly them."""
    def get(h, k):
        return h[k] if isinstance(h, dict) else getattr(h, k)

    def label(h):
        for where in ("extra", "context"):
            d = (h.get(where) if isinstance(h, dict) else getattr(h, where, None)) or {}
            if isinstance(d.get("cells"), str):
                return d["cells"]
            if d.get("col") is not None and not d.get("col_last"):      # tables: the column number
                return f"col {d['col']}"
        return None

    single: dict[tuple, float] = {}                 # strongest match of each column by itself
    for h in hits:
        if not is_pair(label(h)):
            key = (get(h, "file"), get(h, "locator"), label(h), get(h, "generator"), get(h, "seed"))
            single[key] = max(single.get(key, 0.0), get(h, "excess_bits"))
    kept: dict[tuple, list] = {}
    drop: set[int] = set()
    pairs = [i for i, h in enumerate(hits) if is_pair(label(h))]
    for i in sorted(pairs, key=lambda i: (-get(hits[i], "n"), -get(hits[i], "excess_bits"))):
        h = hits[i]
        n, _, m = parse(label(h))
        where = (get(h, "file"), get(h, "locator"))
        source = (get(h, "generator"), get(h, "seed"))
        if any(single.get((*where, f"col {j + 1}", *source), 0.0) >= get(h, "excess_bits") for j in (n, m)):
            drop.add(i)
            continue
        rows = (get(h, "obs_start"), get(h, "obs_end"))
        same = kept.setdefault((*where, min(n, m), max(n, m), *source), [])
        if any(min(rows[1], e) > max(rows[0], s) for s, e in same):
            drop.add(i)
        else:
            same.append(rows)
    return [h for i, h in enumerate(hits) if i not in drop]
