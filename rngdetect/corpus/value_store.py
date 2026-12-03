"""Saved sequences for data-reuse scans: one Parquet file per unit, one row per extracted sequence.

The PDF screen (`pmc_pdfs`) writes `<run>/values/<unit>.parquet` with every sequence it extracts
(matched or not): the full values, where they came from, and hash keys that make reuse a GROUP BY:

    import duckdb
    duckdb.sql('''
        SELECT key_affine, count(DISTINCT pmcid) AS papers, list(DISTINCT pmcid) AS pmcids, min(n) AS n
        FROM '/media/dan/24tb/rngdetect_runs/pmc_pdfs_full/values/*.parquet'
        WHERE n >= 8 AND key_affine IS NOT NULL
        GROUP BY key_affine HAVING papers > 1 ORDER BY n DESC''')

Keys (signed int64, from the first 8 bytes of BLAKE2b; NULL when undefined):
- `key_exact`: the values in units of their precision, rounded (`round(v / precision)`), in order.
  Equal for the same printed table column, or the same markers at the same scale.
- `key_affine`: the z-scores `(v - mean) / sd` rounded to 0.001, in order, with the sign chosen so the
  first |z| > 0.01 is positive. Equal for the same data re-plotted at any scale, offset or axis
  direction (a PDF y axis runs downwards, so a plot and its mirror image share it). NULL if sd = 0.
- `key_affine_coarse`: the same rounded to 0.01, for re-digitised or re-rounded copies.
- `key_sorted`: `key_affine`'s rounded |z| profile sorted (|z| so the axis direction does not matter),
  for the same values in another order.
Rounding near a boundary can split copies across two keys; `values` is kept so a scan can confirm or
widen a candidate (correlation of `values`, near-duplicates within a paper, x/y pairs by `family`).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


def _h(a: np.ndarray) -> int:
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(a, dtype=np.int64).tobytes(),
                                          digest_size=8).digest(), "little", signed=True)


def keys(values: np.ndarray, precision: float) -> dict:
    v = np.asarray(values, dtype=np.float64)
    out = {"key_exact": None, "key_affine": None, "key_affine_coarse": None, "key_sorted": None}
    v = v[np.isfinite(v)]
    if v.size == 0:
        return out
    p = precision if precision and np.isfinite(precision) and precision > 0 else None
    if p is not None:
        out["key_exact"] = _h(np.rint(v / p))
    sd = float(v.std())
    if v.size < 2 or not sd > 0:
        return out
    z = (v - v.mean()) / sd
    big = np.flatnonzero(np.abs(z) > 0.01)
    if big.size and z[big[0]] < 0:
        z = -z
    out["key_affine"] = _h(np.rint(z * 1000))
    out["key_affine_coarse"] = _h(np.rint(z * 100))
    out["key_sorted"] = _h(np.sort(np.rint(np.abs(z) * 1000)))
    return out


def rows_for(article: dict, seqs: list[dict]) -> list[dict]:
    """`article`: pmcid, pdf_md5, url. `seqs`: fileset.parse_file(..., keep_all=True)["all"]."""
    rows = []
    for i, s in enumerate(seqs):
        prov = s["provenance"]
        v = np.asarray(s["values"], dtype=np.float64)
        bbox = prov.get("bbox")
        cal = s.get("calibration")
        fin = v[np.isfinite(v)]
        rows.append({
            "pmcid": article["pmcid"], "pdf_md5": article.get("pdf_md5"), "url": article.get("url"),
            "seq": i, "kind": prov.get("source_kind"), "locator": prov.get("locator"),
            "family": prov.get("family"), "axis": prov.get("axis"), "scope": prov.get("scope"),
            "bbox": None if bbox is None else [float(b) for b in bbox],
            "role_hint": s.get("role_hint"), "covariate_label": s.get("covariate_label") or None,
            "matched": bool(s.get("matched")), "n": int(v.size),
            "precision": float(s["precision"]) if s.get("precision") is not None else None,
            "cal_a": None if cal is None else float(cal[0]), "cal_b": None if cal is None else float(cal[1]),
            "mean": float(fin.mean()) if fin.size else None,
            "sd": float(fin.std()) if fin.size else None,
            **keys(v, s.get("precision")),
            "values": v.tolist(),
            "extra": json.dumps(prov.get("extra") or {}, default=str),
        })
    return rows


def write(path: Path, rows: list[dict]) -> None:
    """Atomic: a kill mid-write leaves no partial file under the final name."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([
        ("pmcid", pa.string()), ("pdf_md5", pa.string()), ("url", pa.string()), ("seq", pa.int32()),
        ("kind", pa.string()), ("locator", pa.string()), ("family", pa.string()), ("axis", pa.string()),
        ("scope", pa.string()), ("bbox", pa.list_(pa.float64())), ("role_hint", pa.string()),
        ("covariate_label", pa.string()), ("matched", pa.bool_()), ("n", pa.int32()),
        ("precision", pa.float64()), ("cal_a", pa.float64()), ("cal_b", pa.float64()),
        ("mean", pa.float64()), ("sd", pa.float64()),
        ("key_exact", pa.int64()), ("key_affine", pa.int64()), ("key_affine_coarse", pa.int64()),
        ("key_sorted", pa.int64()), ("values", pa.list_(pa.float64())), ("extra", pa.string()),
    ], metadata={"rngdetect_value_store": str(SCHEMA_VERSION)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
    os.replace(tmp, path)
