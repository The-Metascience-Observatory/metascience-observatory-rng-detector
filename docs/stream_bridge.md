# Replaying mixed NumPy RandomState calls

This CPU experiment starts with a single verified stream prefix, then tests
a bounded set of possible next calls. It does not change the detector or
its evidence thresholds. Keep the original worksheet, row numbers, labels
and missing-value mask alongside any numeric index.

Use the full five-part RandomState state. A variate offset refers to a
specified draw stream. Its difference from another variate offset need
not be the number of consumed random words. A cached standard normal
survives an intervening shuffle, integer sample or uniform call. When a
continuous prefix has odd length, the second column may line up only
after its first observation. Always replay that observation too.

Run from the repository root with NumPy and SciPy installed. The workbook
examples below also require openpyxl.

```python
import numpy as np
from benchmark.stream_bridge import Call, after, proposals, walk

# Plant an odd-length anchor, a permutation, then a rounded column.
rng = np.random.RandomState(42)
anchor = rng.standard_normal(25)
values = rng.permutation(["A"] * 10 + ["B"] * 15)
y = np.round(rng.normal(10, 3, 25), 2)

state = after(42, [(Call("normal"), 25)])
targets = [(values, proposals(values)), (y, dict(decimals=2))]
for path, final_state in walk(state, targets, budget=10000):
    print(path)
```

The first step compares labels in row order. Possible operations include
permutation, shuffle, randint, choice, binomial and Poisson draws.
Specify distributions and parameters through explicit Call objects.
The continuous step checks signed affine and exponentiated affine fits.
Use categorical or threshold_intervals to report conditional fits of
uniform cutoffs, and disclose the explored order and parameter choices.

When a worksheet has been sorted, joint_rows compares the multiset of
aligned tuples. It preserves ties and counts. Sorting a label vector
constructed from the same frequencies would discard all evidence of
its order. The helper rejects unaligned or missing entries. With
`advance(..., paired=(predicted, observed))`, the companion must vary.
Tied companion values still allow swaps within a tie.

## Checks

```bash
python -m pytest -n 0 -q tests/test_stream_bridge.py
python -m benchmark.replay_peerj_21549 peerj-14-21549-s001.xlsx
python -m benchmark.replay_cutting cutting.xlsx
```

The second command uses the original [PeerJ workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC13525744.1/peerj-14-21549-s001.xlsx).
The third uses [PLOS ONE supplement S5](https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0339854.s005).
Both check the workbook digest. For PeerJ, the expected match is 240/240
strengths and 240/240 labels. The PLOS sheet is explicitly named
`cutting_tests_simulated`. Its 300 lengths and 300 pass indicators provide
a test of interleaved calls. The thresholds 0.7, 0.9 and 0.5 are examples
within fitted intervals. The printed matches describe the data
as deposited. Their use in the paper and any disclosure of simulation
require a separate check. Alternate calls can give observationally
equivalent sequences. These controls use fixed models and cannot estimate
an error rate for the complete search.
