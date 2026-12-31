"""Replay the six columns in PLOS ONE, doi:10.1371/journal.pone.0339854, S5.

See https://blacklight.science/posts/papers-report-rng-data/recipes/PMC12858020/
for the seed and the three length models. The pass thresholds are exploratory.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import openpyxl

from .stream_bridge import threshold_intervals

SHA256 = "03a9b3ca32fb446039ae24c3ff976866e22dc288ed0f5bf9aab8ebbf77cf5236"
PARAMS = ((.29, .11, .70), (.36, .14, .90), (.43, .19, .50))


def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("workbook checksum differs")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        grid = book["cutting_tests_simulated"]
        return np.array(list(grid.iter_rows(min_row=6, max_row=105, min_col=3,
                                            max_col=8, values_only=True)), dtype=float)
    finally:
        book.close()


def score(values, seed=20251022, *, shift=0, omit=False):
    rng = np.random.RandomState(seed)
    rows = []
    for j, (mu, sigma, p) in enumerate(PARAMS):
        z = rng.normal(mu, sigma, 100)
        observed = values[:, 2*j+1]
        if shift:
            rng.random_sample(shift)
        intervals = [(l, h) for label, l, h, _ in threshold_intervals(rng.get_state(), observed)
                     if label == 1]
        u = rng.random_sample(100) if not omit else np.full(100, np.nan)
        length = np.round(np.maximum(0, z), 4)
        rows.append(dict(angle=20+j*10, length=int(np.sum(values[:, 2*j] == length)),
                         passes=None if omit else int(np.sum(observed == (u < p))),
                         threshold=p, interval=None if omit else intervals))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    values = read(args.workbook)
    start = perf_counter()
    result = score(values)
    altered = values.copy()
    altered[-1, -1] = 1 - altered[-1, -1]
    controls = dict(wrong_seed=score(values, 20251023), shift=score(values, shift=1),
                    no_uniforms=score(values, omit=True), flip_one=score(altered))
    print(json.dumps(dict(replay=result, controls=controls, seconds=perf_counter()-start),
                     indent=2))
    if any(x["length"] != 100 or x["passes"] != 100 for x in result):
        raise SystemExit("replay mismatch")


if __name__ == "__main__":
    main()
