"""Numeric columns (and rows of wide tables) from spreadsheets and delimited text files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .model import Provenance, Sequence

WIDE_MIN_COLS = 8


def _decimals(values: np.ndarray) -> int:
    for d in range(0, 10):
        if np.all(np.abs(np.round(values, d) - values) < 1e-9):
            return d
    return 10


def _read(path: Path) -> dict[str, pd.DataFrame]:
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=None, header=None)
    if suf in (".csv", ".tsv", ".txt"):
        sep = "\t" if suf == ".tsv" else None
        return {"": pd.read_csv(path, sep=sep, header=None, engine="python", on_bad_lines="skip")}
    return {}


def _sequence(vals: np.ndarray, kind_axis: str, path: str, sheet: str, label: str, rng: str) -> Sequence | None:
    vals = vals[np.isfinite(vals)]
    if len(vals) < config.MIN_POINTS or np.ptp(vals) <= 0:
        return None
    if np.all(np.diff(vals) >= 0) or np.all(np.diff(vals) <= 0):      # monotone: index or sorted column
        return None
    prec = 0.5 * 10.0 ** (-_decimals(vals))
    prov = Provenance("tabular", path, f"sheet {sheet}" if sheet else "", label, kind_axis, "family", None, {"cells": rng})
    return Sequence(vals, True, prov, prec, "data")


def extract(path: str | Path) -> list[Sequence]:
    path = Path(path)
    try:
        sheets = _read(path)
    except Exception:
        return []
    out: list[Sequence] = []
    for sheet, df in sheets.items():
        if df is None or df.empty:
            continue
        num = df.apply(pd.to_numeric, errors="coerce")
        nonempty = df.notna()
        for j in range(num.shape[1]):
            col = num.iloc[:, j].to_numpy(dtype=np.float64)
            ne = nonempty.iloc[:, j].to_numpy()
            if ne.sum() == 0 or np.isfinite(col).sum() < 0.5 * ne.sum():
                continue
            header = df.iloc[:, j].dropna().astype(str).iloc[0] if ne.any() else f"col{j}"
            if not np.isfinite(num.iloc[:, j].dropna().iloc[0] if num.iloc[:, j].notna().any() else np.nan):
                header = str(df.iloc[:, j].dropna().iloc[0])
            s = _sequence(col, "column", str(path), sheet, f"{header}", f"col {j + 1}")
            if s is not None:
                out.append(s)
        numeric_cols = int((np.isfinite(num.to_numpy(dtype=np.float64)).sum(axis=0) >= config.MIN_POINTS).sum())
        if num.shape[1] >= WIDE_MIN_COLS:
            for i in range(num.shape[0]):
                row = num.iloc[i].to_numpy(dtype=np.float64)
                if np.isfinite(row).sum() >= config.MIN_POINTS:
                    label = str(df.iloc[i].dropna().iloc[0]) if nonempty.iloc[i].any() else f"row{i}"
                    s = _sequence(row, "row", str(path), sheet, label, f"row {i + 1}")
                    if s is not None:
                        out.append(s)
    return out
