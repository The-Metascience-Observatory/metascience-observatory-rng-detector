"""Registry of seeded generator streams.

A *stream* is the sequence of standard draws (N(0,1) or U[0,1)) a generator emits after
seeding, for one distribution family and one parity alignment. Every block of normal or
uniform draws a program makes is a contiguous window of one of these streams (see docs/method.md),
so the index only needs these streams, not every possible program.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import atp, matlab, numpy_legacy, numpy_generator, python_random, r_mt, spss, stata, vba


@dataclass(frozen=True)
class StreamSpec:
    generator: str      # 'numpy_legacy' | 'numpy_pcg64' | 'numpy_mt19937' | 'python_random' | 'r_mt' | 'matlab' | 'matlab_v5' | 'matlab_v4' | 'stata_mt64' | 'stata_kiss32' | 'vba_*' (vba.MODES) | 'atp_win' | 'atp_mac' | 'spss_mc' | 'spss_mt'
    family: str         # 'normal' | 'uniform'
    alignment: str      # 'even' | 'odd' | '' (parity of raw doubles consumed before the block)
    variant: str = ""   # e.g. 'normalvariate'
    word_shift: int = 0 # 1 = an odd number of 32-bit words consumed before (shuffle, randint, choice)

    @property
    def name(self) -> str:
        parts = [self.generator, self.family]
        if self.variant:
            parts.append(self.variant)
        if self.alignment:
            parts.append(self.alignment)
        if self.word_shift:
            parts.append(f"w{self.word_shift}")
        return ":".join(parts)

    @property
    def max_seed(self) -> int:
        return {"numpy_legacy": 2**32 - 1, "numpy_pcg64": 2**63, "numpy_mt19937": 2**63,
                "python_random": 2**63, "r_mt": 2**31 - 1, "matlab": 2**32 - 1,
                "matlab_v5": 2**32 - 1, "matlab_v4": 2**32 - 1,   # legacy: the export marks rejected seeds
                "stata_mt64": 2**31 - 1, "stata_kiss32": 2**31 - 1,
                **dict.fromkeys(vba.MODES, 2**32 - 1), **atp.MAX_SEED,
                **dict.fromkeys(spss.GENERATORS, 2**31 - 1)}[self.generator]

    def index_seeds(self, seeds: list[int]) -> list[int]:
        """The seeds to index for this stream: those within range, for VBA one per distinct
        starting state (the unseeded session stream once), and for legacy MATLAB those the
        export shows MATLAB accepted."""
        ok = [s for s in seeds if s <= self.max_seed]
        if self.generator in vba.MODES:
            return vba.index_seeds(self.generator, ok)
        if self.generator in ("matlab_v5", "matlab_v4"):
            return matlab.valid_seeds(self.generator, self.family, ok)
        if self.generator in spss.GENERATORS:
            return spss.index_seeds(self.generator, self.family, ok)
        return ok

    def snippet(self, seed: int) -> str:
        """Human-readable code that reproduces this stream."""
        notes = []
        if self.alignment == "odd":
            notes.append("after an odd number of uniform draws")
        if self.word_shift:
            notes.append("after an odd number of 32-bit draws (shuffle/randint/choice)")
        align = ("  # " + "; ".join(notes)) if notes else ""
        out = SNIPPETS[(self.generator, self.family, self.variant)].format(seed=seed, align=align)
        if self.generator.startswith("stata") and seed == stata.LAUNCH_SEED:
            out += "   // also a fresh Stata session with no set seed, if these are its first draws"
        if self.generator == "spss_mc" and seed == spss.DEFAULT_SEED:
            out += "   * also a fresh SPSS session with no SET SEED, if these are its first draws"
        if self.generator == "matlab_v5" and seed == 0:
            out += "   % also a fresh MATLAB R2006b-or-earlier session, if these are its first draws"
        if self.generator == "numpy_legacy" and self.family == "uniform" and not self.word_shift:
            alias = matlab.rand_alias(seed)
            if alias:
                out += f"   # same stream: {alias}"
            out += f"   # also SPSS: SET RNG=MT MTINDEX={seed}. RV.UNIFORM(a, b)"
        return out


SNIPPETS = {
    ("numpy_legacy", "normal", ""): "np.random.seed({seed}); np.random.normal(loc, scale, n){align}",
    ("numpy_legacy", "uniform", ""): "np.random.seed({seed}); np.random.uniform(low, high, n){align}",
    ("numpy_pcg64", "normal", ""): "rng = np.random.default_rng({seed}); rng.normal(loc, scale, n)",
    ("numpy_pcg64", "uniform", ""): "rng = np.random.default_rng({seed}); rng.uniform(low, high, n)",
    ("numpy_mt19937", "normal", ""): "rng = np.random.Generator(np.random.MT19937({seed})); rng.normal(loc, scale, n)",
    ("numpy_mt19937", "uniform", ""): "rng = np.random.Generator(np.random.MT19937({seed})); rng.uniform(low, high, n)",
    ("python_random", "normal", ""): "random.seed({seed}); [random.gauss(mu, sigma) for _ in range(n)]{align}",
    ("python_random", "normal", "normalvariate"): "random.seed({seed}); [random.normalvariate(mu, sigma) for _ in range(n)]",
    ("python_random", "uniform", ""): "random.seed({seed}); [random.uniform(a, b) for _ in range(n)]{align}",
    ("r_mt", "normal", ""): "set.seed({seed}); rnorm(n, mean, sd){align}",
    ("r_mt", "uniform", ""): "set.seed({seed}); runif(n, min, max)",
    ("matlab", "normal", ""): "rng({seed}); mu + sigma*randn(n,1)   % MATLAB, or normrnd(mu, sigma, n, 1)",
    ("matlab_v5", "uniform", ""): "rand('state',{seed}); a + (b-a)*rand(n,1)   % MATLAB legacy v5 generator",
    ("matlab_v5", "normal", ""): "randn('state',{seed}); mu + sigma*randn(n,1)   % MATLAB legacy v5 generator",
    ("matlab_v4", "uniform", ""): "rand('seed',{seed}); a + (b-a)*rand(n,1)   % MATLAB legacy v4 generator",
    ("matlab_v4", "normal", ""): "randn('seed',{seed}); mu + sigma*randn(n,1)   % MATLAB legacy v4 generator",
    ("stata_mt64", "uniform", ""): "set seed {seed}; generate x = runiform(a, b)   // Stata 14+",
    ("stata_mt64", "normal", "invnormal"): "set seed {seed}; generate x = m + s*invnormal(runiform())   // Stata 14+",
    ("stata_mt64", "normal", ""): "set seed {seed}; generate x = rnormal(m, s)   // Stata 14+",
    ("stata_kiss32", "uniform", ""): "set seed {seed}; generate x = a + (b-a)*uniform()   // Stata 13 or earlier (kiss32)",
    ("stata_kiss32", "normal", "invnormal"): "set seed {seed}; generate x = m + s*invnorm(uniform())   // Stata 13 or earlier (kiss32)",
    ("stata_kiss32", "normal", ""): "set seed {seed}; generate x = rnormal(m, s)   // Stata 13 or earlier (kiss32)",
    ("vba_randomize", "uniform", ""): "Rnd -1: Randomize {seed}: x = a + (b - a) * Rnd   ' VBA / Excel macro",
    ("vba_randomize", "normal", "invnormal"): "Rnd -1: Randomize {seed}: x = m + s * WorksheetFunction.Norm_S_Inv(Rnd)   ' VBA / Excel macro",
    ("vba_randomize_fresh", "uniform", ""): "Randomize {seed}: x = a + (b - a) * Rnd   ' VBA, first seeding of a fresh session",
    ("vba_randomize_fresh", "normal", "invnormal"): "Randomize {seed}: x = m + s * WorksheetFunction.Norm_S_Inv(Rnd)   ' VBA, first seeding of a fresh session",
    ("vba_rnd_neg", "uniform", ""): "x = Rnd(-{seed}) then x = Rnd, Rnd, ...   ' VBA; scaled a + (b - a) * x",
    ("vba_rnd_neg", "normal", "invnormal"): "x = Rnd(-{seed}) then Rnd, Rnd, ... through WorksheetFunction.Norm_S_Inv   ' VBA",
    ("vba_fresh", "uniform", ""): "x = a + (b - a) * Rnd   ' VBA with no Randomize or Rnd(-s): every fresh session gives this stream",
    ("vba_fresh", "normal", "invnormal"): "x = m + s * WorksheetFunction.Norm_S_Inv(Rnd)   ' VBA with no seeding: every fresh session gives this stream",
    ("atp_win", "uniform", ""): "Data Analysis > Random Number Generation: Uniform between a and b, Random Seed {seed}   ' Excel for Windows, Analysis ToolPak",
    ("atp_win", "normal", "bisect"): "Data Analysis > Random Number Generation: Normal (mean m, sd s), Random Seed {seed}   ' Excel for Windows, Analysis ToolPak",
    ("atp_mac", "uniform", ""): "Data Analysis > Random Number Generation: Uniform between a and b, Random Seed {seed}   ' Excel for Mac, Analysis ToolPak",
    ("atp_mac", "normal", "bisect"): "Data Analysis > Random Number Generation: Normal (mean m, sd s), Random Seed {seed}   ' Excel for Mac, Analysis ToolPak",
    ("spss_mc", "uniform", ""): "SET RNG=MC SEED={seed}. COMPUTE x = RV.UNIFORM(a, b).   * SPSS (MC, the SPSS 12 compatible default generator)",
    ("spss_mc", "normal", ""): "SET RNG=MC SEED={seed}. COMPUTE x = RV.NORMAL(m, s).   * SPSS (MC, the SPSS 12 compatible default generator)",
    ("spss_mt", "uniform", ""): "SET RNG=MT MTINDEX={seed}. COMPUTE x = RV.UNIFORM(a, b).   * SPSS (Mersenne Twister)",
    ("spss_mt", "normal", ""): "SET RNG=MT MTINDEX={seed}. COMPUTE x = RV.NORMAL(m, s).   * SPSS (Mersenne Twister)",
}

STREAM_SPECS: list[StreamSpec] = [
    StreamSpec("numpy_legacy", "normal", "even"),
    StreamSpec("numpy_legacy", "normal", "odd"),
    StreamSpec("numpy_legacy", "uniform", ""),
    StreamSpec("numpy_legacy", "normal", "even", word_shift=1),
    StreamSpec("numpy_legacy", "normal", "odd", word_shift=1),
    StreamSpec("numpy_legacy", "uniform", "", word_shift=1),
    StreamSpec("numpy_pcg64", "normal", ""),
    StreamSpec("numpy_pcg64", "uniform", ""),
    StreamSpec("numpy_mt19937", "normal", ""),
    StreamSpec("numpy_mt19937", "uniform", ""),
    StreamSpec("python_random", "normal", "even"),
    StreamSpec("python_random", "normal", "odd"),
    StreamSpec("python_random", "normal", "", "normalvariate"),
    StreamSpec("python_random", "uniform", ""),
    StreamSpec("python_random", "normal", "even", word_shift=1),
    StreamSpec("python_random", "normal", "odd", word_shift=1),
    StreamSpec("python_random", "uniform", "", word_shift=1),
    StreamSpec("r_mt", "normal", "even"),
    StreamSpec("r_mt", "normal", "odd"),
    StreamSpec("r_mt", "uniform", ""),
    StreamSpec("matlab", "normal", ""),     # needs a MATLAB export; skipped at build time without one
    StreamSpec("matlab_v5", "uniform", ""), # legacy rand('state',s): same export
    StreamSpec("matlab_v5", "normal", ""),  # legacy randn('state',s)
    StreamSpec("matlab_v4", "uniform", ""), # legacy rand('seed',s)
    StreamSpec("matlab_v4", "normal", ""),  # legacy randn('seed',s)
    StreamSpec("stata_mt64", "uniform", ""),
    StreamSpec("stata_mt64", "normal", "", "invnormal"),
    StreamSpec("stata_kiss32", "uniform", ""),
    StreamSpec("stata_kiss32", "normal", "", "invnormal"),
    StreamSpec("stata_mt64", "normal", ""),     # rnormal(): needs a Stata export, skipped without one
    StreamSpec("stata_kiss32", "normal", ""),   # rnormal() under kiss32: same export
    *(StreamSpec(m, fam, "", var) for m in vba.MODES
      for fam, var in (("uniform", ""), ("normal", "invnormal"))),
    *(StreamSpec(m, fam, "", var) for m in atp.MODES
      for fam, var in (("uniform", ""), ("normal", "bisect"))),
    # SPSS export only. MT uniforms are numpy_legacy:uniform (same MT19937 stream), not indexed twice.
    StreamSpec("spss_mc", "uniform", ""),
    StreamSpec("spss_mc", "normal", ""),
    StreamSpec("spss_mt", "normal", ""),
]

SPEC_BY_NAME = {s.name: s for s in STREAM_SPECS}

_SINGLE: dict[str, Callable[..., np.ndarray]] = {
    "numpy_legacy": numpy_legacy.generate,
    "numpy_pcg64": numpy_generator.generate_pcg64,
    "numpy_mt19937": numpy_generator.generate_mt19937,
    "python_random": python_random.generate,
    "r_mt": r_mt.generate,
    **{g: (lambda gen: lambda fam, al, seed, n: matlab.generate(fam, al, seed, n, generator=gen))(g)
       for g in matlab.GENERATORS},
    "stata_mt64": lambda fam, al, seed, n: stata.generate("mt64", fam, seed, n),
    "stata_kiss32": lambda fam, al, seed, n: stata.generate("kiss32", fam, seed, n),
    **{m: (lambda mode: lambda fam, al, seed, n: vba.generate(mode, fam, seed, n))(m) for m in vba.MODES},
    **{m: (lambda mode: lambda fam, al, seed, n: atp.generate(mode, fam, seed, n))(m) for m in atp.MODES},
    **{g: (lambda gen: lambda fam, al, seed, n: spss.generate(gen, fam, seed, n))(g) for g in spss.GENERATORS},
}


def generate(spec: StreamSpec, seed: int, length: int) -> np.ndarray:
    fam = spec.variant or spec.family
    if spec.word_shift:
        return _SINGLE[spec.generator](fam, spec.alignment, seed, length, word_shift=spec.word_shift)
    return _SINGLE[spec.generator](fam, spec.alignment, seed, length)


def generate_many(spec: StreamSpec, seeds: list[int], length: int) -> np.ndarray:
    """[n_seeds, length] array. R is batched through one Rscript call, Stata is vectorised; the rest loop."""
    if spec.generator == "r_mt":
        return r_mt.generate_many(spec.family, spec.alignment, seeds, length)
    if spec.generator in matlab.GENERATORS:
        return matlab.generate_many(spec.family, spec.alignment, seeds, length, generator=spec.generator)
    if spec.generator in vba.MODES:                    # vectorised over seeds
        return vba.generate_many(spec.generator, spec.variant or spec.family, seeds, length)
    if spec.generator in atp.MODES:                    # vectorised over seeds
        return atp.generate_many(spec.generator, spec.variant or spec.family, seeds, length)
    if spec.generator in spss.GENERATORS:
        return spss.generate_many(spec.generator, spec.family, seeds, length)
    if spec.generator.startswith("stata_"):            # vectorised over seeds
        return stata.generate_many(spec.generator[6:], spec.variant or spec.family, seeds, length)
    out = np.empty((len(seeds), length), dtype=np.float64)
    for i, s in enumerate(seeds):
        out[i] = generate(spec, s, length)
    return out
