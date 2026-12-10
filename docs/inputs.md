# Inputs

What `rngdetect extract` and `rngdetect screen` read. All inputs become `Sequence` objects (`rngdetect/sources/model.py`); matchers never see the
source. Adapters live in `rngdetect/sources/` and are chosen by extension in `registry.py`:

- **PDF** (`pdf_vector.py`): vector markers per page in drawing order; embedded images
  ≥ 300 px are passed to the raster adapter; text tables are read by `fulltext_tables.py`
  (below).
- **Tables in the paper's own full text** (`fulltext_tables.py`; JATS or Elsevier XML, HTML,
  PDF). XML and HTML end in `jats_tables.grid_sequences` and PDF columns use the same
  `parse_cell`, so cell parsing matches the Europe
  PMC screen (leading number, ±, CI, %, unicode minus, scientific notation and `× 10^-5`,
  decimal commas, double-encoding repair; a numeric superscript is a footnote mark, not a digit).
  - **XML:** every JATS `<table-wrap>`, plus Elsevier `ce:table` CALS tables.
  - **HTML:** every `<table>`.
  - **PDF:** numeric columns are rebuilt from the page's words. Numbers that share a centre
    or a right edge within 2.5 pt form a column, which breaks at vertical gaps over 2.6 line
    pitches. Runs of 8 or more values are kept, and monotone runs (line and page numbers,
    axis ticks) are dropped.
  - PyMuPDF's `find_tables` was tried and dropped. Its line strategy needs ruled tables, and
    its text strategy turned whole two-column pages into one grid.
  - Checked on one published table: its XML and its PDF give the same two tier-1 hits.
- **Word tables** (`docx_tables.py`): `.docx` with python-docx, `.doc` converted first with
  LibreOffice (`soffice`). A merged cell is read once, at its first position.
- **SVG** (`svg.py`): `<use>`, `<circle>`, `<rect>`, `<path>` in document order with transforms.
- **Raster** (`raster.py`, PNG/JPG/TIFF/BMP/WebP, and the first frame of a GIF; images over 50
  megapixels are skipped and counted as `images_skipped.too_many_pixels`): blob detection with distance-transform splitting of
  touching markers, one family per size and colour; order-free and paired matching only;
  precision 0.5 px. Line-drawn 'x' and '+' markers, which break into arm fragments, are found
  separately (`strokes.py`): per saturated hue, line filters along the marker's two arms, a
  centre where both are inked (local maxima, one per peak region; a colour layer with more
  than 5,000 candidates is texture and is skipped), and a subpixel centroid. Blob families that are just their
  fragments are flagged. Heavily overlapping markers merge and are lost, so dense strip plots are only
  partially recovered, and groups need about 30 points before an order-free match carries
  enough evidence. Each family is judged for whether it plausibly is a set of plot markers,
  and the screener skips the rest:
  - shape identity: blob masks scaled to 16×16 must match the family's median template
    (copies of one glyph), which rejects text and cell nuclei;
  - isolation: at most half the blobs may have other ink of a different family beside them,
    left/right or above/below, which rejects horizontal and rotated text and tick labels;
  - at least 9 px per blob, which rejects dither and dot hatching;
  - no lattice, which rejects pattern fills; no evenly spaced runs or chains, which rejects
    dotted gridlines and marker-decorated model lines;
  - character recognition (Tesseract, optional): images that still hold a plausible family of
    20+ blobs are read upright and rotated 90°; a family is rejected as text when over 30% of
    its blobs fall inside recognised words containing a character no marker resembles (a digit
    1 to 9, or a letter outside `oO0QDCceaunvVxXsSzZ`). Rows of
    markers misread as "oo" or "00" therefore do not count. Reading at ±45° was tried and
    dropped, because Tesseract then reads tilted triangles and squares as characters.

  Calibrated against matplotlib figures saved as PNG and JPEG at 100 to 300 dpi (all series
  pass) and 16 randomly sampled biomedical papers whose blob families were text, histology,
  hatching or dotted lines (10 of 424 families pass, none with 30 or more points).

  Two plot-canvas gates, added 2026-11-08 after CT scans produced false marker families:
  - **Image level:** an image whose modal colour has luminance below 180 is not screened at
    all. That covers CT, MRI, X-ray, fluorescence, photos and satellite maps. Each file's
    result records the count as `images_skipped.dark_background`.
  - **Family level:** a family is rejected when less than half of its padded bounding box is
    background. This catches photos, maps, renderings and scan panels in composite figures.
  - **Measured but not gated:**
    - The grey-level entropy of the ink: anti-aliased colour scatters measure 4.0–4.8 bits,
      the same as photos.
    - The background fraction in a ring around each marker: dense real scatters measure 0.1–0.35
      because their neighbours are other markers, like specks on tissue.
  - **Calibration:** 327 images with plausible families, from a 345-paper neuroimaging-heavy
    corpus, checked by eye. A known JPEG positive (overlapping cross markers) passes, with a background fraction of 0.96.
- **Tabular** (`tabular.py`): every numeric column and, for wide sheets (8 or more columns),
  every numeric row; precision inferred from the number of decimals of the values.
  - Spreadsheets and text: xlsx, xlsm, xlsb (calamine), xls, csv, tsv, txt. A file named `.xls`
    that is really tab-separated text or HTML is read as what it is.
  - Text files: the separator is tab, semicolon or bar when most lines hold the same number of
    them, otherwise the most frequent of those and the comma. UTF-8, UTF-16 and cp1252 are read.
  - Text cells may use a unicode minus, a trailing `%`, thousands separators (`1,234.5`) or a
    decimal comma (`0,85`). `1,234` alone is read as 1234 unless other cells of the column show
    decimal commas.
  - Limits: the first 100,000 rows of a sheet (`config.SHEET_MAX_ROWS`; text files are read only
    that far) and 2,000 row sequences per file (`config.ROW_SEQS_PER_FILE`; the rest are counted
    in the result's `rows_skipped`).
  - Statistics packages, via pyreadstat:
    - SPSS: sav, zsav, por;
    - Stata: dta;
    - SAS: sas7bdat, xpt.

    Labelled variables give their stored codes, and variable names become the labels.
  - R: rds, RData, rda, via pyreadr. R itself is never run, because R before 4.4 can run code
    from a crafted file (CVE-2024-27322).
  - MATLAB: mat. Versions 4 to 7 are read with scipy.io and version 7.3 with h5py. Each numeric
    variable is a sheet: a vector is one column, and a matrix keeps its columns. Struct fields
    become `s.field` and cell array entries `c{k}`.
- **Archives** (`archive.py`): zip, rar (`unrar`), 7z (`7z`), tar, tar.gz/tgz, and gz.
  - Each supported member is copied to a private temporary file and read by its own adapter.
  - Nested archives are opened 2 levels deep.
  - Hits name the member as `archive.zip::dir/file.sav`. `archive.local_path` turns that name
    back into a real file.
  - Skipped members are listed in the result's `archive_members_skipped`: encrypted members, links
    and devices, anything past the caps (512 MB per member, 2 GB and 5,000 members per archive
    level), and members their reader could not open (`reader failed`).

Adding a channel (HTML figures, PPTX charts, Plotly JSON) is one module plus a registry entry.
