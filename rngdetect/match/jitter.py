"""Plot jitter recognised from a matched block, after matching.

The extraction-time rules (sources/common.py: `axis_roles`, `strip_jitter`) decide from the plot's
geometry alone, and on 2026-11-18 they had let through 163 papers whose matched axis the triage
agent judged to be plot jitter (ggplot2 `geom_jitter`, seaborn `stripplot`, `x + runif(...)`):
most of those plots carry no numeric tick labels to tell the category axis from the data axis.

A matched block says more than the geometry. Jitter is a UNIFORM offset, and the strip it makes is
narrow beside the spread of the same markers along the other axis, which carries the measured
values. Three things are not jitter and are kept:
- a block as wide as or wider than the other axis's spread (a generated value column);
- markers whose other axis runs in drawing order (a time series: a constant level plus
  `0.005 * rand` noise, 2026-11-18 Nature Communications DAC trace, is generated data);
- markers whose other axis also matched the same seed (both coordinates drawn: points spread
  uniformly over rectangles, 2026-11-18 Sensors pedestrian measurements).

Measured with scripts/jitter_eval.py against the papers the triage agent had labelled.
"""
from __future__ import annotations

import numpy as np

FIGURE_KINDS = {"pdf_vector", "svg", "raster", "pdf_image"}
MAX_WIDTH_RATIO = 1.0         # block width / the same markers' spread along the other axis
MAX_ORDER_RANK_CORR = 0.9     # |rank correlation| of the other axis with drawing order (a series)
MIN_POINTS = 8
ARTEFACT = "plot jitter: a narrow uniform strip beside the spread of the other axis"


def is_uniform(generator: str) -> bool:
    parts = generator.split(":")
    return len(parts) > 1 and parts[1] == "uniform"


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 1.0
    return float(np.corrcoef(ra, rb)[0, 1])


def block_is_jitter(generator: str, values, other) -> bool:
    """`values`: the matched block on its axis; `other`: the same markers on the other axis."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(other, dtype=float)
    if not is_uniform(generator) or len(v) < MIN_POINTS or len(w) != len(v):
        return False
    spread = float(np.ptp(w))
    if spread <= 0:
        return False
    if float(np.ptp(v)) / spread >= MAX_WIDTH_RATIO:
        return False
    return abs(_rank_corr(w, np.arange(len(w)))) < MAX_ORDER_RANK_CORR


def _get(h, k):
    return h[k] if isinstance(h, dict) else getattr(h, k)


def _set(h, k, v):
    if isinstance(h, dict):
        h[k] = v
    else:
        setattr(h, k, v)


def settle_jitter_blocks(hits) -> dict:
    """The per-file pass after `block_is_jitter` has judged each block (hit_from_block):

    1. Undo it where the other axis of the same markers matched the same seed: both coordinates
       were generated, so neither is display jitter.
    2. Where most uniform blocks of one sequence (family, axis, scope) and seed are jitter, the rest
       are too: one program drew the strips, and a block at the width threshold (a strip as wide as
       its category's spread) is the same jitter, not a separate generated column.

    Works on Hit objects and their dicts. Returns {'restored': n, 'joined': n}."""
    def key(h, *extra):
        return (_get(h, "file"), _get(h, "locator"), _get(h, "family"), *extra, _get(h, "seed"))

    axes: dict[tuple, set] = {}
    for h in hits:
        if _get(h, "axis") in ("x", "y"):
            axes.setdefault(key(h), set()).add(_get(h, "axis"))
    out = {"restored": 0, "joined": 0}
    for h in hits:
        before = (_get(h, "extra") or {}).get("jitter_block")
        if not before or before.get("restored"):
            continue
        if len(axes.get(key(h), ())) > 1:
            _set(h, "tier", before["tier"])
            _set(h, "role_hint", before["role"])
            ex = _get(h, "extra")
            ex["jitter_block"] = {**before, "restored": "the other axis matched the same seed"}
            if ex.get("artefact") == ARTEFACT:
                del ex["artefact"]
            out["restored"] += 1
    groups: dict[tuple, list] = {}
    for h in hits:
        if is_uniform(_get(h, "generator")):
            groups.setdefault(key(h, _get(h, "axis"), _get(h, "scope")), []).append(h)
    for g in groups.values():
        flagged = [h for h in g if _get(h, "role_hint") == "jitter"]
        rest = [h for h in g if _get(h, "role_hint") != "jitter"]
        if rest and len(flagged) > len(rest):
            for h in rest:
                ex = _get(h, "extra")
                ex["jitter_block"] = {"tier": _get(h, "tier"), "role": _get(h, "role_hint"),
                                      "joined": f"{len(flagged)} of {len(g)} uniform blocks of this sequence and seed are jitter"}
                ex["artefact"] = ARTEFACT
                _set(h, "tier", 3)
                _set(h, "role_hint", "jitter")
                out["joined"] += 1
    return out
