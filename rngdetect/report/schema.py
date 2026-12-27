"""Hit records written to JSON, one per matched block or sorted cluster."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..index.lookup import StreamIndex
from ..match.ordered import Block
from ..match.evidence import log10_chance
from ..match.jitter import ARTEFACT as JITTER_ARTEFACT, FIGURE_KINDS, block_is_jitter
from ..match.scoring import tier
from ..match.sorted_match import SortedHit
from ..match.trend import TrendHit
from ..sources.column_pairs import is_pair, parse as parse_pair
from ..sources.model import Sequence


@dataclass
class Hit:
    tier: int
    kind: str                  # 'ordered' | 'sorted' | 'trend' | 'paired'
    source_kind: str
    file: str
    locator: str
    family: str
    axis: str
    scope: str
    role_hint: str
    generator: str
    seed: int
    offset: int
    n: int
    obs_start: int
    obs_end: int
    a: float
    b: float
    r: float
    fisher_z: float
    max_abs_resid: float
    rel_resid: float
    n_clipped: int
    excess_bits: float         # evidence beyond the size of the search, in bits
    log10_chance: float        # log10 expected number of equally good chance matches in the search
    snippet: str
    loc: float | None = None       # data value at standard draw 0 (calibrated axes only)
    scale: float | None = None     # signed data-units change per unit standard draw (calibrated axes only)
    observed: list[float] = field(default_factory=list)
    generated: list[float] = field(default_factory=list)
    observed_data_units: list[float] | None = None
    member_indices: list[int] | None = None
    bbox: list[float] | None = None      # matched cloud's extent: PDF points (pdf_vector), pixels (raster, pdf_image)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _common(seq: Sequence, index: StreamIndex, stream_id: int):
    spec = index.spec(stream_id)
    seed = index.seed(stream_id)
    p = seq.provenance
    return spec, seed, p


def _with_cells(extra: dict, p) -> dict:
    """Carry a spreadsheet sequence's 'col N' / 'row N' label into the hit, so the exporter can
    name the matched cells (report.workbench._sheet_cells_label)."""
    cells = (p.extra or {}).get("cells")
    if is_pair(cells) or (p.source_kind == "tabular" and isinstance(cells, str)):
        extra["cells"] = cells
        if is_pair(cells):
            hi, op, lo = parse_pair(cells)
            extra["column_pair"] = {"noisy": hi + 1, "base": lo + 1, "operation": op}
            extra.setdefault("note", f"the matched values are column {hi + 1} {'minus' if op == 'minus' else 'divided by'} "
                                     f"column {lo + 1}, row by row: one column is the other "
                                     f"{'plus' if op == 'minus' else 'times'} generated values")
    return extra


def hit_from_block(seq: Sequence, b: Block, index: StreamIndex) -> Hit:
    spec, seed, p = _common(seq, index, b.stream_id)
    stream = index.stream(b.stream_id)
    idx = np.arange(b.obs_start, b.obs_end)
    gen = b.fit.a + b.fit.b * stream[b.offset + idx]
    vr = float(np.ptp(seq.values)) or 1.0
    rel = b.fit.max_abs_resid / vr
    t = tier("ordered", b.n_fit, b.excess_bits, seq.role_hint, p.source_kind)
    role = seq.role_hint
    extra = {"clipped_indices": b.clipped, "stream_offset_of_obs0": b.offset}
    if b.precision is not None:              # a coarser run of a mixed-precision column (ordered.coarse_runs)
        extra["block_precision"] = b.precision
    other = (p.extra or {}).get("other_axis")
    if (role != "jitter" and other is not None and p.source_kind in FIGURE_KINDS and len(other) >= b.obs_end
            and block_is_jitter(spec.name, seq.values[idx], np.asarray(other)[idx])):
        extra["jitter_block"] = {"tier": t, "role": role}      # restore_both_axes may undo it
        extra["artefact"] = JITTER_ARTEFACT
        role, t = "jitter", 3
    loc = scale = None
    obs_du = None
    if seq.calibration is not None:
        c = seq.calibration
        loc, scale = float(c(b.fit.a)), float(c.b * b.fit.b)
        obs_du = [float(v) for v in c(seq.values[idx])]
    return Hit(t, "ordered", p.source_kind, p.file, p.locator, p.family, p.axis, p.scope, role,
               spec.name, seed, b.stream_position, b.n_fit, b.obs_start, b.obs_end,
               b.fit.a, b.fit.b, b.fit.r, b.fit.fisher_z, b.fit.max_abs_resid, rel, len(b.clipped),
               b.excess_bits, log10_chance(b.excess_bits), spec.snippet(seed), loc, scale,
               [float(v) for v in seq.values[idx]], [float(v) for v in gen], obs_du,
               p.extra.get("member_indices"), list(p.bbox) if p.bbox else None, _with_cells(extra, p))


def hit_from_sorted(seq: Sequence, h: SortedHit, index: StreamIndex) -> Hit:
    spec, seed, p = _common(seq, index, h.stream_id)
    stream = index.stream(h.stream_id)
    o = np.sort(seq.values[h.cluster_indices])
    win = np.sort(stream[h.offset:h.offset + h.n])
    gen = h.fit.a + h.fit.b * (win if h.fit.b >= 0 else win[::-1])
    vr = float(np.ptp(o)) or 1.0
    rel = h.fit.max_abs_resid / vr
    t = tier("sorted", h.n, h.excess_bits, seq.role_hint, p.source_kind)
    loc = scale = None
    if seq.calibration is not None:
        c = seq.calibration
        loc, scale = float(c(h.fit.a)), float(c.b * h.fit.b)
    members = [int(i) for i in h.cluster_indices]
    if p.extra.get("member_indices"):
        members = [int(p.extra["member_indices"][i]) for i in h.cluster_indices]
    return Hit(t, "sorted", p.source_kind, p.file, p.locator, p.family, p.axis, p.scope, seq.role_hint,
               spec.name, seed, h.offset, h.n, int(h.cluster_indices.min()), int(h.cluster_indices.max()) + 1,
               h.fit.a, h.fit.b, h.fit.r, h.fit.fisher_z, h.fit.max_abs_resid, rel, 0,
               h.excess_bits, log10_chance(h.excess_bits), spec.snippet(seed), loc, scale,
               [float(v) for v in o], [float(v) for v in gen], None, members,
               list(p.bbox) if p.bbox else None,
               _with_cells({"note": "order-free match: sorted observed values vs sorted generator window"}, p))


def hit_from_trend(seq: Sequence, h: TrendHit, index: StreamIndex) -> Hit:
    spec, seed, p = _common(seq, index, h.stream_id)
    n = len(seq.values)
    r = h.rho
    z = float(np.arctanh(min(r, 1 - 1e-16)) * np.sqrt(max(h.n - 3, 1)))
    t = tier("trend", h.n, h.excess_bits, seq.role_hint, p.source_kind)
    trend = " + ".join(f"{c:.6g}*{h.covariate}^{k}" if k else f"{c:.6g}" for k, c in enumerate(h.coef))
    note = (f"{p.axis} = {trend} + {h.scale:.6g} * draw[{h.offset} + i]; "
            f"polynomial trend of degree {h.degree} in {h.covariate}")
    loc = scale = None
    obs_du = None
    if seq.calibration is not None:
        c = seq.calibration
        scale = float(c.b * h.scale)
        obs_du = [float(v) for v in c(seq.values)]
    return Hit(t, "trend", p.source_kind, p.file, p.locator, p.family, p.axis, p.scope, seq.role_hint,
               spec.name, seed, h.offset, h.n, 0, n,
               float(h.coef[0]), h.scale, r, z, h.max_abs_resid, h.rel_resid, 0,
               h.excess_bits, log10_chance(h.excess_bits), spec.snippet(seed), loc, scale,
               [float(v) for v in seq.values], [float(v) for v in h.fitted], obs_du,
               p.extra.get("member_indices"), list(p.bbox) if p.bbox else None,
               _with_cells({"note": note, "trend_degree": h.degree, "trend_coef": h.coef, "covariate": h.covariate,
                "noise_scale": h.scale, "noise_share_of_spread": round(h.noise_sd_ratio, 4),
                "stream_offset_of_obs0": h.offset}, p))


def hit_from_paired(seq: Sequence, h, index: StreamIndex, Y: np.ndarray) -> Hit:
    """Paired 2D match (match.paired.PairedHit) of a family's x values (seq) and y values (Y)."""
    from ..match.paired import _windows
    spec, seed, p = _common(seq, index, h.stream_id)
    X = seq.values
    wx, wy = _windows(index.stream(h.stream_id), h.offset, h.n, h.layout)
    order = np.argsort(h.gen_idx)
    gi, oi = h.gen_idx[order], h.obs_idx[order]
    ox, oy = X[oi], Y[oi]
    gx, gy = h.ax + h.bx * wx[gi], h.ay + h.by * wy[gi]
    r = float(np.corrcoef(ox, gx)[0, 1]) if len(gi) > 2 else 0.0
    z = float(np.arctanh(min(abs(r), 1 - 1e-16)) * np.sqrt(max(len(gi) - 3, 1)))
    t = tier("paired", h.k, h.excess_bits, seq.role_hint, p.source_kind)
    span = float(max(np.ptp(X), np.ptp(Y))) or 1.0
    y_pos = {"xy": h.offset + h.n, "yx": h.offset, "zip": h.offset + 1, "zip_yx": h.offset}[h.layout]
    x_pos = {"xy": h.offset, "yx": h.offset + h.n, "zip": h.offset, "zip_yx": h.offset + 1}[h.layout]
    note = (f"{h.k} of {h.n} generated (x, y) points land within {h.tol:.3g} of a plotted marker "
            f"(x = draw[{x_pos} + i], y = draw[{y_pos} + i], layout {h.layout}); "
            f"chance per point {h.p0:.2e}; drawing order not used")
    return Hit(t, "paired", p.source_kind, p.file, p.locator, p.family, "xy", p.scope, seq.role_hint,
               spec.name, seed, h.offset, h.k, 0, len(X), h.ax, h.bx, r, z, h.max_resid,
               h.max_resid / span, 0, h.excess_bits, log10_chance(h.excess_bits), spec.snippet(seed),
               None, None, [float(v) for v in ox], [float(v) for v in gx], None,
               [int(i) for i in oi], list(p.bbox) if p.bbox else None,
               {"note": note, "layout": h.layout, "n_drawn": h.n, "matched": h.k, "x_stream_position": x_pos,
                "y_stream_position": y_pos, "ax": h.ax, "bx": h.bx, "ay": h.ay, "by": h.by, "tol": h.tol,
                "rms_resid": h.rms, "chance_per_point": h.p0, "observed_y": [float(v) for v in oy],
                "generated_y": [float(v) for v in gy], "generator_indices": [int(i) for i in gi]})
