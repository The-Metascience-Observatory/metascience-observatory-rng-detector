"""One seeded figure through every adapter; each must recover the seed."""

import numpy as np
import pytest

from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.match.sorted_match import match_sorted
from rngdetect.sources import registry

SEED = 11


@pytest.fixture(scope="module")
def figure_files(tmp_path_factory):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    d = tmp_path_factory.mktemp("figs")
    np.random.seed(SEED)
    groups = [np.random.normal(c, 4, 40) for c in (60, 70, 80)]        # strip-plot style, 3 categories
    fig, ax = plt.subplots(figsize=(4, 3))
    for i, g in enumerate(groups):
        ax.scatter(g, np.full(40, i) + np.random.uniform(-0.2, 0.2, 40), s=12)
    ax.set_xlabel("accuracy")
    files = {}
    for ext in ("pdf", "svg", "png"):
        p = d / f"fig.{ext}"
        fig.savefig(p, dpi=300)
        files[ext] = p
    plt.close(fig)
    # a sparser figure for the raster channel: overlapping markers merge into blobs in a bitmap
    np.random.seed(SEED)
    sparse = [np.random.normal(c, 8, 30) for c in (40, 80, 120)]
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, g in enumerate(sparse):
        ax.scatter(g, np.full(30, i) + np.random.uniform(-0.45, 0.45, 30), s=3)
    files["png_sparse"] = d / "fig_sparse.png"
    fig.savefig(files["png_sparse"], dpi=300)
    plt.close(fig)
    import pandas as pd
    np.random.seed(SEED)
    df = pd.DataFrame({"subject": range(1, 41), "score": np.round(np.random.normal(50, 10, 40), 2),
                       "ctrl": np.round(np.random.uniform(0, 1, 40), 3)})
    files["xlsx"] = d / "source.xlsx"
    df.to_excel(files["xlsx"], index=False)
    files["csv"] = d / "source.csv"
    df.to_csv(files["csv"], index=False)
    return files, groups


def _seeds_found(seqs, ix):
    found = []
    for s in seqs:
        for b in match_ordered(s, ix):
            found.append((ix.seed(b.stream_id), ix.spec(b.stream_id).family, s.provenance.axis, s.role_hint, b.n))
    return found


def test_pdf_vector_adapter(figure_files, small_index_dir):
    files, groups = figure_files
    seqs = registry.extract(files["pdf"])
    assert seqs
    kinds = {s.provenance.source_kind for s in seqs}
    assert "pdf_vector" in kinds
    fam = [s for s in seqs if s.provenance.scope == "family" and s.provenance.axis == "x"]
    assert fam and fam[0].role_hint == "data" and len(fam[0]) == 120
    yfam = [s for s in seqs if s.provenance.scope == "family" and s.provenance.axis == "y"]
    assert yfam and yfam[0].role_hint == "jitter"
    ix = StreamIndex(small_index_dir)
    found = _seeds_found(seqs, ix)
    assert any(seed == SEED and fam_ == "normal" and axis == "x" and n >= 40 for seed, fam_, axis, _, n in found)
    assert any(seed == SEED and fam_ == "uniform" and axis == "y" for seed, fam_, axis, _, _ in found)   # jitter is a seed oracle
    assert fam[0].calibration is not None and abs(fam[0].calibration(fam[0].values).mean() - np.mean(groups)) < 1.0


def test_svg_adapter(figure_files, small_index_dir):
    files, _ = figure_files
    seqs = registry.extract(files["svg"])
    assert seqs and all(s.provenance.source_kind == "svg" for s in seqs)
    ix = StreamIndex(small_index_dir)
    found = _seeds_found(seqs, ix)
    assert any(seed == SEED and fam_ == "normal" and n >= 40 for seed, fam_, _, _, n in found)


def test_raster_adapter_unordered(figure_files, small_index_dir):
    files, _ = figure_files
    seqs = registry.extract(files["png_sparse"])
    assert seqs and all(not s.ordered for s in seqs)
    ix = StreamIndex(small_index_dir)
    xs = [s for s in seqs if s.provenance.axis == "x" and s.provenance.extra.get("plausible")]
    assert len([s for s in xs if len(s) >= 28]) == 3      # one plausible family per colour series
    hits = []
    for s in xs:
        hits += match_sorted(s, ix, stream_ids=ix.stream_ids_for_seeds([SEED]), max_offset=500, rel_resid=2e-3)
    assert any(h.n == 30 and ix.spec(h.stream_id).family == "normal" for h in hits)
    # the dense figure loses markers to overlap but must still extract without error
    assert registry.extract(files["png"])
    # axis labels and tick glyphs must not be taken for markers
    for s in seqs:
        if s.provenance.extra.get("plausible"):
            assert s.provenance.extra["shape_diff"] <= 0.11


def test_tabular_adapter(figure_files, small_index_dir):
    files, _ = figure_files
    ix = StreamIndex(small_index_dir)
    for key in ("xlsx", "csv"):
        seqs = registry.extract(files[key])
        labels = {s.provenance.family for s in seqs}
        assert "score" in labels and "ctrl" in labels and "subject" not in labels    # monotone index skipped
        score = [s for s in seqs if s.provenance.family == "score"][0]
        assert abs(score.precision - 0.005) < 1e-9
        found = _seeds_found(seqs, ix)
        assert any(seed == SEED and fam_ == "normal" for seed, fam_, _, _, _ in found)
        assert any(seed == SEED and fam_ == "uniform" for seed, fam_, _, _, _ in found)


def _speckled_scan(h=300, w=300, seed=0):
    """A CT/MRI-like image: dark background, a grey 'body' with bright round specks."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(0.42 * min(h, w)), (90, 90, 90), -1)
    img = np.clip(img.astype(int) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    for _ in range(60):
        r = rng.uniform(-0.35, 0.35, 2) * min(h, w)
        cv2.circle(img, (int(w / 2 + r[0]), int(h / 2 + r[1])), 3, (235, 235, 235), -1)
    return img


def test_dark_background_image_is_not_screened():
    """CT, MRI and fluorescence images have a dark modal colour; bright specks must not become markers."""
    from rngdetect.sources import raster
    raster.SKIPPED.clear()
    seqs = raster.extract_array(_speckled_scan(), "pdf_image", "x.pdf", "page 1 image 1")
    assert seqs == []
    assert raster.SKIPPED == [("page 1 image 1", "dark_background")]


def test_scan_panel_beside_a_plot_keeps_only_the_plot(figure_files):
    """A composite figure on a white page: a speckled grey scan panel next to a real scatter. The
    specks fail the canvas test (their box is mostly ink); the scatter's markers still pass."""
    import cv2
    from rngdetect.sources import raster
    files, _ = figure_files
    plot = cv2.cvtColor(cv2.imread(files["png_sparse"]), cv2.COLOR_BGR2RGB)
    scan = _speckled_scan(plot.shape[0], plot.shape[0], seed=1)
    scan[:, :] = np.where(scan.sum(axis=2, keepdims=True) < 30, 120, scan)   # grey surround, no black
    page = np.full((plot.shape[0] + 40, plot.shape[1] + scan.shape[1] + 60, 3), 255, np.uint8)
    page[20:20 + plot.shape[0], 20:20 + plot.shape[1]] = plot
    page[20:20 + scan.shape[0], 40 + plot.shape[1]:40 + plot.shape[1] + scan.shape[1]] = scan
    seqs = raster.extract_array(page, "pdf_image", "x.pdf", "page 1 image 1")
    ok = [s for s in seqs if s.provenance.extra.get("plausible") and s.provenance.axis == "x"]
    assert len([s for s in ok if len(s) >= 28]) == 3                     # the three plot series
    x0 = 40 + plot.shape[1]
    assert not any(np.median(s.values if s.provenance.axis == "x" else []) > x0 for s in ok if len(s) >= 8)


def test_region_tone_separates_canvas_from_scan(figure_files):
    import cv2
    from rngdetect.sources import raster
    files, _ = figure_files
    plot = cv2.cvtColor(cv2.imread(files["png_sparse"]), cv2.COLOR_BGR2RGB)
    white = np.array([248, 248, 248])
    h, w = plot.shape[:2]
    frac_plot, _ = raster.region_tone(plot, white, (0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h))
    scan = _speckled_scan(200, 200)
    scan[scan.sum(axis=2) < 30] = 120
    frac_scan, _ = raster.region_tone(scan, white, (50, 50, 150, 150))
    assert frac_plot > 0.8 and frac_scan < raster.TONE_MIN_BG_FRACTION
