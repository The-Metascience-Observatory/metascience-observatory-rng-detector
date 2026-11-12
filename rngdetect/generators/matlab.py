"""MATLAB generators.

Default generator: rng(seed) / rng(seed, 'twister') with Mersenne Twister (generator 'matlab').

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

Legacy generators (generators 'matlab_v5' and 'matlab_v4'), from the same export:
rand('state', s) / randn('state', s) select the MATLAB 5 generators (v5uniform, v5normal), which
were also the start-up default up to R2006b (state 0, so seed 0 here is an old fresh session);
rand('seed', s) / randn('seed', s) select the MATLAB 4 generator. Old code still runs these in
current MATLAB. rand and randn are separate generators in legacy mode, so each family is one
stream per seed. Seeds MATLAB rejects are exported as NaN blocks and left out of the index.

randi / randperm: also exported (randi.bin, randperm.bin, consumption.bin) but not indexed. Their
output is integers, which the affine fingerprint matcher cannot use yet (integer draws are
deferred, see README). `check_export` reports whether they are simple functions of the rand
stream and how many stream draws they consume, which decides whether a rand block after them is
still a window of the indexed numpy_legacy:uniform streams.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_SEED_EQUIVALENT = 5489      # MATLAB rng(0) == MT19937 init_genrand(5489)

# (generator, family) -> export file
EXPORT_FILES = {
    ("matlab", "normal"): "randn.bin",
    ("matlab_v5", "uniform"): "legacy_v5uniform.bin",
    ("matlab_v5", "normal"): "legacy_v5normal.bin",
    ("matlab_v4", "uniform"): "legacy_v4uniform.bin",
    ("matlab_v4", "normal"): "legacy_v4normal.bin",
}
GENERATORS = ("matlab", "matlab_v5", "matlab_v4")


def export_dir() -> Path:
    env = os.environ.get("RNGDETECT_MATLAB_EXPORT")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "rngdetect" / "matlab_export"


def read_manifest(d: Path | None = None) -> dict[str, str]:
    f = (d or export_dir()) / "manifest.txt"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _export_seeds(d: Path) -> list[int]:
    return [int(s) for s in (d / "seeds.txt").read_text().split()]


def _load(generator: str, family: str, length: int | None = None) -> tuple[list[int], np.ndarray]:
    d = export_dir()
    name = EXPORT_FILES.get((generator, family))
    if name is None:
        raise ValueError((generator, family))
    seeds_f, data_f = d / "seeds.txt", d / name
    if not (seeds_f.exists() and data_f.exists()):
        raise RuntimeError(f"no MATLAB {name} export in {d} (run scripts/matlab_export_randn.m in MATLAB)")
    seeds = _export_seeds(d)
    arr = np.memmap(data_f, dtype="<f8", mode="r")
    L = arr.size // len(seeds)
    if L * len(seeds) != arr.size or (length is not None and L < length):
        raise RuntimeError(f"MATLAB {name} has {L} draws per seed, {length} needed")
    return seeds, arr.reshape(len(seeds), L)[:, :length]


def generate_many(family: str, alignment: str, seeds: list[int], length: int,
                  generator: str = "matlab") -> np.ndarray:
    have, arr = _load(generator, family, length)
    row = {s: i for i, s in enumerate(have)}
    missing = [s for s in seeds if s not in row]
    if missing:
        raise RuntimeError(f"MATLAB export lacks {len(missing)} seeds (e.g. {missing[:5]})")
    out = np.stack([np.asarray(arr[row[s]]) for s in seeds])
    if np.isnan(out[:, 0]).any():
        raise RuntimeError(f"MATLAB rejected some requested seeds for {generator}:{family} (NaN blocks)")
    return out


def generate(family: str, alignment: str, seed: int, length: int, generator: str = "matlab") -> np.ndarray:
    return generate_many(family, alignment, [seed], length, generator=generator)[0]


def valid_seeds(generator: str, family: str, seeds: list[int]) -> list[int]:
    """`seeds` minus those MATLAB rejected (NaN blocks in the export). Unchanged without an
    export: the build then skips the spec with the export's RuntimeError."""
    try:
        have, arr = _load(generator, family, 1)
    except (RuntimeError, ValueError, OSError):
        return seeds
    ok = {s for s, v in zip(have, np.asarray(arr[:, 0])) if not np.isnan(v)}
    return [s for s in seeds if s in ok]


def rand_alias(seed: int) -> str | None:
    """MATLAB code emitting the numpy_legacy:uniform stream of `seed`, if any."""
    if seed == DEFAULT_SEED_EQUIVALENT:
        return "MATLAB rng(0) / rng('default') / fresh session: rand(n,1)"
    if seed == 0:
        return None                     # MATLAB rng(0) is seed 5489, not this stream
    return f"MATLAB rng({seed}); rand(n,1)"


def _mt_seed(seed: int) -> int:
    return DEFAULT_SEED_EQUIVALENT if seed == 0 else seed


# ----------------------------------------------------------------------------- export check

def _ints(d: Path, name: str, per_seed: int, ns: int) -> np.ndarray:
    a = np.fromfile(d / name, dtype="<u2")
    if a.size != per_seed * ns:
        raise RuntimeError(f"{name}: {a.size} values, expected {per_seed * ns}")
    return a.reshape(ns, per_seed).astype(np.int64)


def _find(stream: np.ndarray, block: np.ndarray) -> int | None:
    hits = np.nonzero(np.abs(stream - block[0]) < 1e-15)[0]
    for k in hits:
        if k + len(block) <= len(stream) and np.allclose(stream[k:k + len(block)], block, rtol=0, atol=1e-15):
            return int(k)
    return None


def check_export(d: Path | None = None) -> list[str]:
    """Human-readable report on an export: rand reimplementation check, randi/randperm as functions
    of the rand stream, stream consumption, legacy seed acceptance. Raises RuntimeError if the
    rand check fails (then nothing else in the export can be trusted)."""
    d = Path(d or export_dir())
    man = read_manifest(d)
    seeds = _export_seeds(d)
    ns = len(seeds)
    out = [f"export {d}: {ns} seeds, MATLAB {man.get('release', '?')}"]

    # rand vs Python
    chk = np.fromfile(d / "rand_check.bin", dtype="<f8")
    nc = chk.size // 16
    chk = chk.reshape(nc, 16)
    bad = [seeds[k] for k in range(nc)
           if not np.array_equal(chk[k], np.random.RandomState(_mt_seed(seeds[k])).random_sample(16))]
    if bad:
        raise RuntimeError(f"rand_check: MATLAB rand differs from the Python reimplementation for seeds {bad}")
    out.append(f"rand: matches numpy_legacy:uniform for all {nc} checked seeds")

    if not man.get("randi_imax"):
        out.append("randi/randperm: not in this export (older script)")
    else:
        imax = [int(x) for x in man["randi_imax"].split()]
        rl = int(man["randi_length"])
        pn = [int(x) for x in man["randperm_n"].split()]
        ri = _ints(d, "randi.bin", len(imax) * rl, ns).reshape(ns, len(imax), rl)
        rp = _ints(d, "randperm.bin", sum(pn), ns)
        u = {k: np.random.RandomState(_mt_seed(seeds[k])).random_sample(4 * rl) for k in range(nc)}

        # randi(imax) == ceil(imax * rand)?
        for j, m in enumerate(imax):
            same = all(np.array_equal(ri[k, j], np.ceil(m * u[k][:rl]).astype(np.int64)) for k in range(nc))
            out.append(f"randi({m}): {'equals' if same else 'is NOT'} ceil({m}*rand) on the first {nc} seeds")

        # randperm(n) == sort order of rand(1,n)?
        o = 0
        for n in pn:
            same = all(np.array_equal(rp[k, o:o + n], np.argsort(u[k][:n], kind="stable") + 1) for k in range(nc))
            out.append(f"randperm({n}): {'equals' if same else 'is NOT'} the sort order of rand(1,{n})")
            o += n

        # consumption: where rand(4,1) after the call sits in the rand stream (and the word-shifted one)
        cons = np.fromfile(d / "consumption.bin", dtype="<f8").reshape(nc, -1, 4)
        labels = [f"randi({m},{j},1)" for m in imax for j in (1, 2, 3)] + [f"randperm({n})" for n in pn]
        for c, lab in enumerate(labels):
            pos = set()
            for k in range(nc):
                rs = np.random.RandomState(_mt_seed(seeds[k]))
                at = _find(u[k], cons[k, c])
                if at is not None:
                    pos.add(f"rand offset {at}")
                    continue
                rs.randint(0, 2**16)            # one 32-bit word: numpy_legacy:uniform:w1
                at = _find(rs.random_sample(4 * rl), cons[k, c])
                pos.add(f"word-shifted offset {at}" if at is not None else "not in either stream")
            out.append(f"after {lab}: {', '.join(sorted(pos))}")

    for name in ("v5uniform", "v5normal", "v4uniform", "v4normal"):
        v = man.get(f"legacy_{name}_valid")
        if v is None:
            out.append(f"legacy {name}: not in this export")
        else:
            err = man.get(f"legacy_{name}_first_error")
            out.append(f"legacy {name}: {v} of {ns} seeds accepted" + (f" (first error: {err})" if err else ""))
    return out
