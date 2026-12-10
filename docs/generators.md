# Generators and seeds

Which generators, stream types and seeds are indexed, and what is not covered.

## Generators indexed

18 generators and 46 stream types (`rngdetect.generators.STREAM_SPECS`).

| generator | streams | notes |
|---|---|---|
| `np.random.seed` / `RandomState` | normal (even/odd), uniform, each also word-shifted | also covers `scipy.stats.*.rvs(random_state=int)` and unseeded SciPy draws after `np.random.seed` |
| `np.random.default_rng` (PCG64) | normal, uniform | |
| `np.random.Generator(MT19937(seed))` | normal, uniform | |
| Python `random.seed` | random, gauss (even/odd), normalvariate; random and gauss also word-shifted | `random.uniform` is affine in `random()` |
| R `set.seed` (Mersenne-Twister, inversion) | runif, rnorm (even/odd) | generated with Rscript at build time |
| MATLAB `rng(seed)` (twister) | `rand`: the NumPy legacy uniform stream (identical numbers). `randn`: from a MATLAB export | MATLAB maps `rng(0)`, `rng('default')` and a fresh session to MT seed 5489, which is indexed. `randn` uses MATLAB's unpublished ziggurat, so its streams are exported once with `scripts/matlab_export_randn.m` (seed list from `rngdetect matlab-seeds`) into `~/.cache/rngdetect/matlab_export/` (or `RNGDETECT_MATLAB_EXPORT`) and checked with `rngdetect matlab-check`; without the export the spec is skipped at build time. `randi` is `ceil(k*rand)` and `randperm` the sort order of `rand`, so both draw from the `rand` stream |
| MATLAB legacy generators: `rand('state', s)` / `randn('state', s)` (`matlab_v5`, the default up to R2006b) and `rand('seed', s)` / `randn('seed', s)` (`matlab_v4`) | uniform and normal, from the same MATLAB export | `rand` and `randn` are seeded separately. State 0 is what a fresh R2006b-or-earlier session starts from. Skipped at build time without the export |
| Stata `set seed s` (Stata 14+: mt64; Stata 13 and earlier: kiss32) | `runiform()` / `uniform()` and `invnormal(runiform())`, generated natively. `rnormal()`: from a Stata export | Both generators are reimplemented from Stata's manuals and reproduce every reference value printed there (mt64 is the reference MT19937-64 `init_genrand64`; kiss32 discards 100 draws after `set seed`). The launch seed 123456789 (a fresh session) is indexed. `rnormal()` uses an undocumented rectangle-wedge-tail method, so its streams must be exported once with `scripts/stata_export_rnormal.do` (seed list from `rngdetect stata-seeds`) into `~/.cache/rngdetect/stata_export/`; until then those specs are skipped |
| VBA `Rnd` (Excel/Access/Word macros, VB6, VBScript): `Rnd -1: Randomize s`, `Randomize s` in a fresh session, `Rnd(-s)`, and no seeding at all (every fresh session) | `a + (b-a)*Rnd` and `NORM.S.INV(Rnd)` (`WorksheetFunction.Norm_S_Inv`), generated natively | The 24-bit LCG of Microsoft KB 231847; reproduces VBA's published fresh-session values (0.7055475, 0.533424, …) and `Rnd(-1)` = 0.224007. `Randomize` is reverse-engineered and matches Wine's VBScript runtime bit for bit on nine seeds (`tests/test_vba.py`); not yet checked against Excel itself. Seeds that `Randomize` hashes to the same state are indexed once, the unseeded stream once. `NORM.S.INV(0)` (Excel `#NUM!`) is NaN in the index |
| Excel Analysis ToolPak, Data Analysis > Random Number Generation with a Random Seed: `atp_win` (Excel for Windows) and `atp_mac` (Excel for Mac) | Uniform and Normal, generated natively | The tool is the C library's `srand(seed)` then `rand()/RAND_MAX` per cell, read from the disassembly of the Mac add-in (Excel 16.116). Windows: Microsoft's `rand()` (`x <- 214013x + 2531011`, 15 bits out), so every uniform is k/32767; seeds above 32767 are not indexed. Mac: Apple's `rand()` (`x <- 16807x mod 2^31-1`). Normal is not `NORM.S.INV`: a bisection against the Abramowitz-Stegun 26.2.17 CDF to 3e-7, reproduced as such (variant `bisect`). The Windows variant is inferred (same source, Microsoft's `rand()`), and neither has been compared with numbers produced by Excel. Unseeded runs, the fill order across several variables and the dialog's other distributions are not covered (`rngdetect/generators/atp.py`) |
| SPSS `SET SEED` (`spss_mc`, the old default generator) and `SET RNG=MT MTINDEX` (`spss_mt`) | `spss_mc`: `RV.UNIFORM` and `RV.NORMAL`. `spss_mt`: `RV.NORMAL` (its uniform is the NumPy legacy uniform stream) | Not reimplemented: indexed from an SPSS export (`scripts/spss_export_streams.sps`, 41 seeds), in the separate `index_spss` |

## Seeds

Seeds: 0 to 1023 plus the ones people type (42, 123, 1234, 12345, years 1990 to 2030, 31415,
666, 777, 999, 9999, 2^31−1, 5489 (MT19937's default seed: MATLAB's default state), 123456789 (Stata's launch seed), 2000000 (SPSS's default `SET SEED`/`SET MTINDEX`), ...). See `rngdetect/generators/seeds.py`.

## Fixed default seeds

Programs that repeat a fixed seed when none is set (a fresh session or run gives the same numbers):

| Program | Default | Covered |
|---|---|---|
| Stata | 123456789 at every launch | yes, both generators; hits note "also a fresh Stata session" |
| SPSS | `SET SEED` / `SET MTINDEX` 2000000 | yes for the 41 exported seeds, with `--index ~/.cache/rngdetect/index_spss` (`scripts/spss_export_streams.sps`) |
| MATLAB | seed 0, which MATLAB maps to MT19937 seed 5489 | yes: `rand` natively, `randn` from the export |
| MATLAB R2006b and earlier | `rand`/`randn` v5 generators at state 0 | with the export (`matlab_v5`, seed 0) |
| Excel VBA `Rnd` without `Randomize` | state 327680 at session start | yes (`vba_fresh`) |
| WinBUGS | fixed starting seed | no: generator not reimplemented |
| Simulink random blocks | seed 0; Band-Limited White Noise 23341; reset at each simulation start | no: generator not reimplemented |
| Mplus | `SEED`, `STSEED`, `BSEED` all 0 | no: generator undocumented |

## Exports

Four stream families cannot be generated from published algorithms and are read from exports made
inside the program itself. The exports are not distributed with this repository. Without one, its
stream types are skipped at build time and everything else is still indexed.

| streams | export script | folder (or environment variable) |
|---|---|---|
| MATLAB `randn`, `matlab_v5`, `matlab_v4` | `scripts/matlab_export_randn.m` (seed list: `rngdetect matlab-seeds`; check: `rngdetect matlab-check`) | `~/.cache/rngdetect/matlab_export/` (`RNGDETECT_MATLAB_EXPORT`) |
| Stata `rnormal()` | `scripts/stata_export_rnormal.do` (seed list: `rngdetect stata-seeds`) | `~/.cache/rngdetect/stata_export/` (`RNGDETECT_STATA_EXPORT`) |
| SPSS `spss_mc`, `spss_mt` | `scripts/spss_export_streams.sps` (written by `scripts/make_spss_export.py`) | `~/.cache/rngdetect/spss_export/` (`RNGDETECT_SPSS_EXPORT`) |

The MATLAB and SPSS exports have been made (MATLAB R2026b, SPSS 32). The Stata `rnormal()` export has
not, so no index built so far holds `stata_*:normal`; Stata's `runiform()` and `invnormal(runiform())`
are generated natively and are indexed.

## Not covered

- Excel `RAND()` and `RANDARRAY()`: they cannot be seeded.
- The Analysis ToolPak's Random Number Generation with a blank seed, and its distributions other than
  uniform and normal.
- WinBUGS, Simulink random blocks and Mplus. Each starts from a fixed seed by default, so each is
  worth indexing if its generator can be reproduced.
- Box-Muller normals in VBA, Octave, Julia, PyTorch and JAX.
- Integer draws (`randint`; MATLAB `randi` and `randperm` are already in the MATLAB export).
- Other distribution families (exponential, gamma, binomial).
