# Changelog

The version is `__version__` in `rngdetect/__init__.py`, also declared in `pyproject.toml`
(`tests/test_tool_stamp.py` fails if they disagree). Every screening result records it in
`provenance.tool` (`tool-stamp/1`: the release, the full commit, whether the package had
uncommitted edits, and a hash of its code). Bump it by hand:

- **MAJOR**: an output or export schema changed in a way that breaks a reader.
- **MINOR**: the same file or paper may now produce different matches or findings (a new
  generator, reader, matcher, threshold or index content).
- **PATCH**: a fix that provably leaves results unchanged.

Two results with the same MAJOR.MINOR differ because of the papers, not the detector.

## 0.2.0 — 2026-12-10

The first bump since the package was created on 2026-11-07; 0.1.0 was stamped on every
result in between, so it does not identify the code. For those results, the commit and
code hash (where recorded) do. Changes that alter results, from the commit history:

- Readers for R, SPSS, Stata, SAS, MATLAB, xlsb, Word tables and archives; arXiv source
  packages (TeX tables, plotted numbers, data files); Europe PMC tables, PMC supplementary
  sheets and PDF tables.
- Generators: Excel VBA `Rnd`/`Randomize` and the Analysis ToolPak, SPSS (from an SPSS
  export), Stata and SPSS default seeds, legacy MATLAB v5/v4 with `randi`/`randperm`.
- Matching: GPU fingerprint lookup and fused matcher, evidence-margin setting, a
  native-generator pass per file type, the post-match block rule for plot jitter.
- PDF table findings anchored to the matched cells and every matched column.
- Screening results carry `tool-stamp/1` in `provenance.tool`.
