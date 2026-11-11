"""Planted positives for the Europe PMC table screen: copy the first N articles of a real shard
and append synthetic articles whose tables hold seeded generator output, written as a new shard.

    python3 benchmark/plant_jats.py <real shard.xml.gz> <out dir> [N]

Writes <out dir>/PLANTED_<shard>.xml.gz and <out dir>/planted_truth.json.
"""

import gzip
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from europePMC_screening_system.screen import iter_articles  # noqa: E402


def article(pmcid, header, rows, label="Table 2"):
    th = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<article><front><article-meta><article-id pub-id-type="pmcid">{pmcid}</article-id>'
            f'<article-id pub-id-type="pmcid-ver">{pmcid}.1</article-id></article-meta></front><body>'
            f'<table-wrap id="tab2"><label>{label}</label><caption><p>Participant characteristics</p></caption>'
            f'<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></table-wrap></body></article>')


def planted():
    out = []
    # 1. np.random.seed(42), 30 values to 2 decimals, at the start of the stream
    np.random.seed(42)
    v = np.random.normal(120, 15, 30)
    out.append(("PMCPLANT1", "numpy_legacy", 42, [[f"S{i+1}", f"{x:.2f}"] for i, x in enumerate(v)], ["ID", "SBP (mmHg)"]))
    # 2. np.random.seed(2024), 3000 draws consumed first, 20 values to 3 decimals
    np.random.seed(2024)
    np.random.normal(size=3000)
    v = np.random.normal(1.2, 0.3, 20)
    out.append(("PMCPLANT2", "numpy_legacy", 2024, [[f"S{i+1}", f"{x:.3f}"] for i, x in enumerate(v)], ["ID", "Creatinine"]))
    # 3. Python random.seed(1234), gauss, 40 values to 1 decimal, mean ± SD cells
    random.seed(1234)
    v = [random.gauss(65, 9) for _ in range(40)]
    out.append(("PMCPLANT3", "python_random", 1234, [[f"S{i+1}", f"{x:.1f} ± 2.1"] for i, x in enumerate(v)], ["ID", "Age"]))
    # 4. default_rng(7), 25 values to 2 decimals
    g = np.random.default_rng(7)
    v = g.normal(5.5, 0.8, 25)
    out.append(("PMCPLANT4", "numpy_pcg64", 7, [[f"S{i+1}", f"{x:.2f}"] for i, x in enumerate(v)], ["ID", "HbA1c"]))
    # 5. np.random.seed(0), only 12 values to 2 decimals (near the limit at the corpus margin)
    np.random.seed(0)
    v = np.random.normal(25, 4, 12)
    out.append(("PMCPLANT5", "numpy_legacy", 0, [[f"G{i+1}", f"{x:.2f}"] for i, x in enumerate(v)], ["Group", "BMI"]))
    # 6. uniform: np.random.seed(123).uniform to 2 decimals, 30 values
    np.random.seed(123)
    v = np.random.uniform(0, 100, 30)
    out.append(("PMCPLANT6", "numpy_legacy", 123, [[f"S{i+1}", f"{x:.2f}"] for i, x in enumerate(v)], ["ID", "Score"]))
    return out


def main(src, out_dir, n=300):
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "PLANTED_" + src.name
    truth = []
    with gzip.open(out_dir / name, "wt", encoding="utf-8") as f:
        f.write("<articles>")
        for k, a in enumerate(iter_articles(src)):
            if k >= n:
                break
            f.write(ET.tostring(a, encoding="unicode"))
        for pmcid, gen, seed, rows, header in planted():
            f.write(article(pmcid, header, rows))
            truth.append({"pmcid": pmcid, "generator": gen, "seed": seed, "n": len(rows)})
        f.write("</articles>")
    (out_dir / "planted_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {out_dir / name}: {n} real + {len(truth)} planted articles")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300)
