"""Evidence tiers."""

from __future__ import annotations

TIER1_EXCESS_BITS = 30.0     # beyond the search size: < 1e-9 expected chance matches of this quality
TIER2_SORTED_EXCESS_BITS = 20.0
CORROBORATED_TIER1_BITS = 60.0


def tier(kind: str, n: int, excess_bits: float, role_hint: str, source_kind: str) -> int:
    """1 = strongest. kind is 'ordered', 'trend', 'paired' or 'sorted'."""
    if role_hint == "jitter":
        return 3
    if kind in ("ordered", "trend", "paired"):   # trend: after removing a fitted polynomial trend;
                                                  # paired: (x, y) points matched as pairs, order lost
        t = 1 if (n >= 20 and excess_bits >= TIER1_EXCESS_BITS) else 2
    else:
        t = 2 if excess_bits >= TIER2_SORTED_EXCESS_BITS else 3
    if source_kind in ("raster", "pdf_image"):
        t = max(t, 2)
    return t


def corroborate(hits) -> None:
    """Independent data-axis blocks from one seed on one page support each other.

    Hits are independent when they cover different stream positions (a family and its own
    cluster matching the same draws are one block, not two). With two or more, every such hit
    becomes at least tier 2, and tier 1 when their combined excess evidence is large.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for h in hits:
        if h.role_hint != "jitter":
            groups[(h.file, h.locator, h.seed)].append(h)
    for g in groups.values():
        blocks = {}
        for h in g:
            key = (h.generator, h.offset)
            if key not in blocks or h.excess_bits > blocks[key]:
                blocks[key] = h.excess_bits
        if len(blocks) < 2:
            continue
        total = sum(blocks.values())
        for h in g:
            h.extra["corroborating_blocks"] = len(blocks) - 1
            h.extra["page_seed_excess_bits"] = total
            if total >= CORROBORATED_TIER1_BITS and h.source_kind not in ("raster", "pdf_image"):
                h.tier = 1
            else:
                h.tier = min(h.tier, 2)
