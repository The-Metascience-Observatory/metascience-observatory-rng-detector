"""How surprising a match is, in bits, against the size of the search that found it.

A match is accepted only when its evidence exceeds log2(search size) by MARGIN_BITS, so the
expected number of chance matches of that quality over the whole search is <= 2^-MARGIN_BITS.
This scales automatically with value precision (rounded spreadsheet columns need more points
than PDF coordinates) and with how many streams and offsets were tried.
"""

from __future__ import annotations

import math

import numpy as np

MARGIN_BITS = 10.0
_SQRT2PI = math.sqrt(2 * math.pi)


def ordered_bits(values: np.ndarray, tol: float, n_fit: int) -> float:
    """Under the null a misaligned window leaves residuals ~ the spread of the values themselves."""
    sd = float(np.std(values))
    if sd <= 0 or n_fit <= 2:
        return 0.0
    p = min(1.0, 2.0 * tol / (sd * _SQRT2PI))
    return (n_fit - 2) * -math.log2(p) if p > 0 else float("inf")


def sorted_bits(sorted_values: np.ndarray, tol: float) -> float:
    """Order statistics of two samples from the same distribution track each other closely and
    their residuals are correlated, so only half the points count and the scale is the mean
    spacing, both conservative."""
    n = len(sorted_values)
    if n <= 4:
        return 0.0
    spacing = float(np.ptp(sorted_values)) / (n - 1)
    if spacing <= 0:
        return 0.0
    p = min(1.0, 2.0 * tol / spacing)
    return (n / 2 - 2) * -math.log2(p) if p > 0 else float("inf")


def search_bits(n_streams: float, n_offsets: float, n_positions: float = 1.0) -> float:
    return math.log2(max(n_streams, 1) * max(n_offsets, 1) * max(n_positions, 1))


def log10_chance(excess_bits: float) -> float:
    """log10 of the expected number of chance matches this good over the whole search."""
    return -excess_bits * math.log10(2)


def set_margin(bits: float) -> None:
    """Raise the acceptance margin, e.g. to 10 + log2(number of sequences) for a corpus run so the
    expected number of chance matches over the whole corpus, not per sequence, stays ~2^-10.
    Matchers read evidence.MARGIN_BITS at call time, so this takes effect in this process."""
    global MARGIN_BITS
    MARGIN_BITS = float(bits)
