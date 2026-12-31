"""Recheck the SBS measurements and FailureMode labels in PeerJ 14:e21549.

Data accessed 2026-12-31 from NIH NLM NCBI PubMed Central on AWS.
Source: https://doi.org/10.7717/peerj.21549 (CC BY 4.0), supplement 1.
The numeric parameters and seed follow Blacklight's published reproduction:
https://blacklight.science/posts/papers-report-rng-data/recipes/PMC13525744/
Group order follows the paper's abstract and counts follow its Table 3.
The interleaved permutation is tested here against the deposited row order.
Run with Python, numpy and openpyxl. Optional argument: local source workbook.
"""

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import openpyxl

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13525744.1/peerj-14-21549-s001.xlsx"
SHA256 = "8c23e84ef8543dd91c740ad168e5ad78e1c83d8511ee75b1b1d731a820c8caab"
GROUPS = {
    "Control": (25.38, 16, 20),
    "Sof-Lex": (31.43, 8, 9),
    "Li-EVE": (25.64, 8, 19),
    "Li-Polish": (29.89, 7, 17),
}


def read(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Workbook differs from the audited version")
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sheets = {}
    try:
        for name in GROUPS:
            header, *rows = wb[name].values
            if len(rows) != 60 or header[1:3] != ("SBS_MPa", "FailureMode"):
                raise ValueError("Unexpected worksheet layout")
            sheets[name] = (np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
    finally:
        wb.close()
    return sheets


def score(sheets, order, seed=42):
    rng = np.random.RandomState(seed)
    counts = {}
    for group in order:
        mean, sd, n_adhesive = GROUPS[group]
        # Both draw operations are independent of the observed cell contents.
        # The parameters below only turn draws into strength predictions.
        z = rng.standard_normal(60)
        labels = rng.permutation(["Adhesive"] * n_adhesive + ["Cohesive"] * (60 - n_adhesive))
        strength = mean + sd * z
        if group == "Control":
            strength = np.maximum(0.1, strength)
        observed, modes = sheets[group]
        counts[group] = [int(np.sum(np.round(strength, 2) == observed)),
                         int(np.sum(labels == modes))]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path)
    args = parser.parse_args()
    if args.workbook:
        data = args.workbook.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read(1_000_000)
    sheets = read(data)
    counts = score(sheets, GROUPS)
    trials = {p: np.sum(list(score(sheets, p).values()), axis=0).tolist()
              for p in itertools.permutations(GROUPS)}
    orders = [p for p, pair in trials.items() if pair == [240, 240]]
    labels_only = [p for p, pair in trials.items() if pair[1] == 240]
    print(json.dumps(dict(source=URL, sha256=SHA256, seed=42,
                          columns=["SBS_MPa", "FailureMode"], per_group=counts,
                          totals=np.sum(list(counts.values()), axis=0).tolist(),
                          exact_orders_out_of_24=orders,
                          exact_label_orders_out_of_24=labels_only,
                          best_other_labels=max(pair[1] for p, pair in trials.items() if p != tuple(GROUPS)),
                          negative_control_seed_43=score(sheets, GROUPS, 43)), indent=2))
    if tuple(GROUPS) not in orders:
        raise SystemExit("Replay did not reproduce all 480 cells")


if __name__ == "__main__":
    main()
