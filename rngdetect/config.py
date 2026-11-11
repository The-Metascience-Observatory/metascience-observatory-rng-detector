"""Paths and tunables shared across the package."""

from __future__ import annotations

import os
from pathlib import Path


def index_dir() -> Path:
    """Where the stream index lives. Outside the project tree by default (it is >1 GB)."""
    env = os.environ.get("RNGDETECT_INDEX")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "rngdetect" / "index"


# Raw stream length kept per (generator, family, alignment, seed).
RAW_LENGTH = 16_000
# Number of leading positions of each stream that are fingerprinted for stage A lookup.
FINGERPRINT_LENGTH = 16_000
# Quantisation step for the two affine invariants of a 4-point window.
BUCKET = 2e-3
# A window whose denominator span is smaller than this fraction of the sequence IQR is skipped.
MIN_SPAN_FRACTION = 0.1
# Reading limits for big tables. A tall sheet gives one short "row" sequence per table row, and a
# 100,000-row sheet once grew a screening worker past 16 GB. A table generated row by row matches
# the stream from its first rows, so only the first ROW_SEQS_PER_FILE row sequences of a file are kept.
SHEET_MAX_ROWS = 100_000
ROW_SEQS_PER_FILE = 2_000
# Minimum sequence length considered at all.
MIN_POINTS = 8
# Minimum number of agreeing fingerprint windows before a candidate is verified.
MIN_SUPPORT = 3
# Seeds given priority in the slow sorted matcher.
SHORTLIST_SEEDS = [0, 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 42, 100, 123, 1234, 12345, 2020, 2021,
                   2022, 2023, 2024, 2025, 2026, 31415, 666, 777, 999, 1000, 9999, 4242]
