"""Corpus-level ranking of screened files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_results(run_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(run_dir).glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            continue
    return out


def summarize(run_dir: Path, min_tier: int = 3) -> pd.DataFrame:
    rows = []
    for r in load_results(run_dir):
        hits = [h for h in r.get("hits", []) if h["tier"] <= min_tier]
        best = min((h["tier"] for h in hits), default=None)
        top = sorted(hits, key=lambda h: (h["tier"], -h["n"]))[:1]
        t = top[0] if top else {}
        rows.append({
            "file": r["file"], "n_sequences": r.get("n_sequences", 0), "n_hits": len(hits),
            "best_tier": best, "tier1": sum(h["tier"] == 1 for h in hits), "tier2": sum(h["tier"] == 2 for h in hits),
            "tier3": sum(h["tier"] == 3 for h in hits),
            "generator": t.get("generator"), "seed": t.get("seed"), "n": t.get("n"), "axis": t.get("axis"),
            "locator": t.get("locator"), "rel_resid": t.get("rel_resid"), "log10_chance": t.get("log10_chance"), "excess_bits": t.get("excess_bits"),
            "seconds": r.get("seconds"), "error": r.get("error"),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["best_tier", "n_hits", "n"], ascending=[True, False, False], na_position="last")
    return df
