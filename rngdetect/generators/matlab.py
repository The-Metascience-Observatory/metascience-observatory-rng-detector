"""MATLAB's default generator: rng(seed) / rng(seed, 'twister') with Mersenne Twister.

rand: identical to np.random.RandomState(seed).random_sample (same MT19937 seeding and the
same 53-bit doubles), so `rand` is already covered by the numpy_legacy:uniform streams, with
one exception: MATLAB maps seed 0 to MT19937's default seed 5489. rng(0), rng('default') and
a fresh MATLAB session therefore emit the numpy_legacy:uniform stream of seed 5489, which is
in the seed list for that reason (rand(n,m) fills column by column, so each column is a
contiguous block of the stream).

randn: MATLAB's ziggurat transform is not published in enough detail to reimplement
bit-exactly, so randn streams are exported from MATLAB itself with
scripts/matlab_export_randn.m and read here. Without the export the spec is skipped at
index-build time (RuntimeError) and nothing else changes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_SEED_EQUIVALENT = 5489      # MATLAB rng(0) == MT19937 init_genrand(5489)


def export_dir() -> Path:
    env = os.environ.get("RNGDETECT_MATLAB_EXPORT")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "rngdetect" / "matlab_export"


def _load(length: int) -> tuple[list[int], np.ndarray]:
    d = export_dir()
    seeds_f, data_f = d / "seeds.txt", d / "randn.bin"
    if not (seeds_f.exists() and data_f.exists()):
        raise RuntimeError(f"no MATLAB randn export in {d} (run scripts/matlab_export_randn.m in MATLAB)")
    seeds = [int(s) for s in seeds_f.read_text().split()]
    arr = np.fromfile(data_f, dtype="<f8")
    L = arr.size // len(seeds)
    if L * len(seeds) != arr.size or L < length:
        raise RuntimeError(f"MATLAB export has {L} draws per seed, {length} needed")
    return seeds, arr.reshape(len(seeds), L)[:, :length]


def generate_many(family: str, alignment: str, seeds: list[int], length: int) -> np.ndarray:
    if family != "normal":
        raise ValueError(family)
    have, arr = _load(length)
    row = {s: i for i, s in enumerate(have)}
    missing = [s for s in seeds if s not in row]
    if missing:
        raise RuntimeError(f"MATLAB export lacks {len(missing)} seeds (e.g. {missing[:5]})")
    return np.stack([arr[row[s]] for s in seeds])


def generate(family: str, alignment: str, seed: int, length: int) -> np.ndarray:
    return generate_many(family, alignment, [seed], length)[0]


def rand_alias(seed: int) -> str | None:
    """MATLAB code emitting the numpy_legacy:uniform stream of `seed`, if any."""
    if seed == DEFAULT_SEED_EQUIVALENT:
        return "MATLAB rng(0) / rng('default') / fresh session: rand(n,1)"
    if seed == 0:
        return None                     # MATLAB rng(0) is seed 5489, not this stream
    return f"MATLAB rng({seed}); rand(n,1)"
