# Published table values reproduced by seeded random-number generators

Each folder documents one paper. The paper presents some table values as data or results, and
a short script reproduces them exactly from a standard random-number generator with a
well-known seed. Those seeds include MATLAB's startup default (`rng('default')`, seed 5489),
`np.random.seed(42)` and `set.seed(0)`.

The scripts are self-contained: plain NumPy, R, MATLAB or GNU Octave. You don't need to trust
any detection tool. Run them and compare the output with the published table.

## Layout of a case folder

| file | contents |
|---|---|
| `README.md` | the paper, the table, the generating recipe, supporting checks, what is not explained, status |
| `table*.csv` | the published values, transcribed from the publisher's JATS XML (Europe PMC open-access subset) |
| `replay.py` | regenerates the values with NumPy and compares every cell; exits non-zero on any mismatch |
| `replay.m` / `replay.R` | the same recipe in MATLAB/Octave or R, where the original was likely written in that language |
| `checks.py` | internal-consistency checks that need no generator (summary statistics, rounding patterns) |
| `compare.csv` | published vs regenerated values, written by `replay.py` |

## How the cases were found

The cases come from the `rngdetect` screen of every table in the Europe PMC open-access corpus:
7.96M articles and 35.7M numeric columns.
- **Index.** The screen indexes the output streams of common generators (NumPy legacy and
  `default_rng`, R, MATLAB, Stata, Python `random`) for 1,104 seeds that people actually type.
- **Search.** It looks for table columns that equal `a + b × stream` within rounding, at any
  stream position.
- **Threshold.** A column is reported only when the chance of an accidental match falls below
  2^−36 per column. That threshold already accounts for the size of the search and the number of
  columns screened.
- **Calibration.** 1,104 random 63-bit seeds that nobody would type gave 0 hits on the pilot.

Every case was then replayed independently and reviewed by hand against the paper's text.

## Reading the cases

A reproduced column shows that the published numbers equal a generator's output. It does not
show how they got there. There are innocent explanations: a placeholder table left in by
mistake, simulated data that was disclosed somewhere we missed, or undisclosed anonymisation.
Each case states what the paper says about the values and what is still unexplained.

## Cases

| folder | where the values are | recipe | cells |
|---|---|---|---|
| `PMC4106113 - BioMed Research International 2014 - liver volumes` | Table 2, patients 21-34 | MATLAB default stream | 56 of 56 |
| `PMC13274890 - PLoS One 2026 - goats` | S1 File, the whole dataset | `np.random.seed(42)` | 1,858 of 1,858 |
| `PMC10636191 - Nat Commun 2023 - striatal latencies` | Source Data, Suppl. Fig. 5g (plotted and tested) | MATLAB default stream | 163 of 183 |
| `PMC12002635 - PLOS Biol 2025 - zona incerta source data` | S1 Data, S5C / S8 / Fig 1C (not what the figures plot) | MATLAB default stream | 212 |

The last two are from the same laboratory. Cases from supplementary spreadsheets come from the
phase 2 screen of the PMC Open Access supplements; the rest from the table screen described above.

## Run everything

    pip install numpy
    python run_all.py

`replay.py` needs only NumPy everywhere. The `checks.py` of the two 2023/2025 cases also use SciPy
(Mann-Whitney and paired t-tests).
