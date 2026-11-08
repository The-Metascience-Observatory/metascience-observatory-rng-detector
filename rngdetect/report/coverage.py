"""What fraction of a screened corpus offers usable input to each channel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .summary import load_results

RASTER_MIN_N = 30   # order-free raster matches need about this many points per cluster
VECTOR_MIN_N = 20


def coverage_table(run_dir: Path) -> pd.DataFrame:
    rows = []
    for r in load_results(run_dir):
        inv = r.get("inventory") or {}
        st = r.get("sequence_stats") or {}
        img = st.get("pdf_image", {})
        vec = st.get("pdf_vector", {})
        tab = st.get("tabular", {})
        rows.append({
            "file": r["file"],
            "error": r.get("error"),
            "pages": inv.get("pages"),
            "scanned": bool(inv.get("images_page_scan")) and not inv.get("pages_with_text"),
            "has_page_scans": bool(inv.get("images_page_scan")),
            "has_figure_images": bool(inv.get("images_figure")),
            "figure_images": inv.get("images_figure", 0),
            "raster_blob_families": img.get("families", 0),
            "raster_marker_families": img.get("plausible_families", img.get("families", 0)),
            "raster_usable": img.get("plausible_n_ge_30", img.get("n_ge_30", 0)) > 0,
            "raster_clouds_ge30": img.get("plausible_n_ge_30", img.get("n_ge_30", 0)),
            "vector_marker_families": vec.get("families", 0),
            "vector_usable": vec.get("n_ge_20", 0) > 0,
            "vector_seqs_ge20": vec.get("n_ge_20", 0),
            "tabular_usable": tab.get("n_ge_20", 0) > 0,
            "any_usable": img.get("plausible_n_ge_30", img.get("n_ge_30", 0)) > 0 or vec.get("n_ge_20", 0) > 0 or tab.get("n_ge_20", 0) > 0,
            "hits_tier1": sum(h["tier"] == 1 for h in r.get("hits", [])),
            "hits_tier2": sum(h["tier"] == 2 for h in r.get("hits", [])),
            "hits_tier3": sum(h["tier"] == 3 for h in r.get("hits", [])),
            "seconds": r.get("seconds"),
        })
    return pd.DataFrame(rows)


def coverage_summary(df: pd.DataFrame) -> str:
    n = len(df)
    if n == 0:
        return "no results"
    ok = df[df["error"].isna()]
    pdf = ok[ok["file"].str.lower().str.endswith(".pdf")]
    m = len(pdf)

    def line(label, k, d=m):
        return f"{label:58s} {k:5d} / {d:<5d} {100 * k / d if d else 0:5.1f}%"

    out = [f"files: {n}, errors: {n - len(ok)}, PDFs screened: {m}", ""]
    out.append(line("PDFs with embedded figure images (>=300 px, not page scans)", int(pdf["has_figure_images"].sum())))
    out.append(line("PDFs that are page scans (images only, little text)", int(pdf["scanned"].sum())))
    out.append(line("PDFs with any same-size blob families in images", int((pdf["raster_blob_families"] > 0).sum())))
    out.append(line("PDFs with plausible plot-marker families in images", int((pdf["raster_marker_families"] > 0).sum())))
    out.append(line(f"PDFs with a usable raster point cloud (>= {RASTER_MIN_N} points)", int(pdf["raster_usable"].sum())))
    out.append(line("PDFs with vector marker families", int((pdf["vector_marker_families"] > 0).sum())))
    out.append(line(f"PDFs with a usable vector sequence (>= {VECTOR_MIN_N} points)", int(pdf["vector_usable"].sum())))
    out.append(line("PDFs with any usable input", int(pdf["any_usable"].sum())))
    out.append("")
    out.append(f"hits: tier 1 in {int((ok['hits_tier1'] > 0).sum())} files, tier 2 in {int((ok['hits_tier2'] > 0).sum())}, "
               f"tier 3 only in {int(((ok['hits_tier3'] > 0) & (ok['hits_tier1'] == 0) & (ok['hits_tier2'] == 0)).sum())}")
    if ok["seconds"].notna().any():
        out.append(f"seconds per file: median {ok['seconds'].median():.1f}, p90 {ok['seconds'].quantile(0.9):.1f}, total {ok['seconds'].sum():.0f}")
    return "\n".join(out)
