"""IBM SPSS Statistics generators, indexed from an export made inside SPSS.

IBM does not document SPSS's two generators exactly enough to reimplement them, so the streams
come from scripts/spss_export_streams.sps (written by scripts/make_spss_export.py), run once in a
fresh SPSS session, like the MATLAB randn and Stata rnormal exports. The export holds 16,000 draws
per stream for 41 seeds, so only those seeds are indexed. Default folder:
~/.cache/rngdetect/spss_export (or RNGDETECT_SPSS_EXPORT); files spss_<mc|mt>_<function>_<seed>.sav.

Generators
  spss_mc  SET RNG = MC (the "SPSS 12 compatible" generator, SPSS's default), seeded by SET SEED.
  spss_mt  SET RNG = MT (Mersenne Twister), seeded by SET MTINDEX.

What the IBM SPSS Statistics 32 export (2026-11-17) shows:
  - UNIFORM(1) and RV.UNIFORM(0,1) give the same stream, and so do NORMAL(1) and RV.NORMAL(0,1).
  - A fresh session with no SET commands equals SET SEED 2000000 under MC (the installation
    default), so the unseeded session needs no stream of its own.
  - MT uniforms with SET MTINDEX s equal NumPy's legacy RandomState(s).random_sample() (MT19937
    init_genrand, 53-bit doubles). The main index already covers that stream for every seed as
    numpy_legacy:uniform, so it is not indexed again (its snippet names SPSS too, and the native
    pass on .sav files includes numpy_legacy:uniform).
  - MT normals are none of NumPy's normal, the inverse normal of one uniform, or Box-Muller on
    those uniforms; the method is unknown, so they too come only from the export.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

GENERATORS = ("spss_mc", "spss_mt")
DEFAULT_SEED = 2_000_000
_FILE_FAMILY = {"uniform": "uniform", "normal": "normal"}


def export_dir() -> Path:
    env = os.environ.get("RNGDETECT_SPSS_EXPORT")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "rngdetect" / "spss_export"


@lru_cache(maxsize=None)
def _load(generator: str, family: str, d: str) -> dict[int, np.ndarray]:
    if generator not in GENERATORS or family not in _FILE_FAMILY:
        raise ValueError((generator, family))
    tag = generator.split("_", 1)[1]
    files = sorted(Path(d).glob(f"spss_{tag}_{_FILE_FAMILY[family]}_*.sav"))
    if not files:
        raise RuntimeError(f"no SPSS {tag} {family} export in {d} (run scripts/spss_export_streams.sps in SPSS)")
    import pyreadstat
    out = {}
    for f in files:
        seed = f.stem.rsplit("_", 1)[1]
        if not seed.isdigit():
            continue
        df, _ = pyreadstat.read_sav(str(f))
        out[int(seed)] = df.iloc[:, 0].to_numpy(dtype=np.float64)
    return out


def export_seeds(generator: str, family: str) -> list[int]:
    try:
        return sorted(_load(generator, family, str(export_dir())))
    except (RuntimeError, ValueError, OSError):
        return []


def index_seeds(generator: str, family: str, seeds: list[int]) -> list[int]:
    """Every exported seed. The export, not the main seed list, decides: it has seeds the list
    lacks (e.g. 20000000), and no other seed can be generated. Unchanged without an export: the
    build then skips the spec with the export's RuntimeError."""
    have = export_seeds(generator, family)
    return have or seeds


def generate_many(generator: str, family: str, seeds: list[int], length: int) -> np.ndarray:
    have = _load(generator, family, str(export_dir()))
    missing = [s for s in seeds if s not in have]
    if missing:
        raise RuntimeError(f"SPSS export lacks {len(missing)} seeds for {generator}:{family} (e.g. {missing[:5]})")
    short = [s for s in seeds if have[s].size < length]
    if short:
        raise RuntimeError(f"SPSS {generator}:{family} has fewer than {length} draws for seeds {short[:5]}")
    return np.stack([have[s][:length] for s in seeds])


def generate(generator: str, family: str, seed: int, length: int) -> np.ndarray:
    return generate_many(generator, family, [seed], length)[0]
