"""arXiv stage A: TeX tables, plotted numbers in TeX, link and seed harvest, and the shard runner."""

import hashlib
import json

import numpy as np
import pytest

from rngdetect.corpus import arxiv_src
from rngdetect.match import evidence, gpu
from rngdetect.sources import tex_plots, tex_tables


@pytest.fixture(autouse=True)
def _reset_margin():
    yield
    evidence.set_margin(10.0)


TABLE = r"""
\begin{table}[t]
\caption{Results on \textbf{all} data. % a comment with & and \\
}\label{tab:res}
\begin{tabular}{l S cc}
\toprule
Method & {Acc} & F1 & Time \\
\midrule
A & 0.912 & $0.81 \pm 0.02$ & \num{1.5e-3} \\
B & 0.853 & $0.77 \pm 0.03$ & $3.4\times10^{-3}$ \\
\multicolumn{2}{c}{C merged} & \textbf{0.90}$^{a}$ & 1\,234.5 \\
D & 0.771 & 0.70{\scriptsize$\pm$0.01} & 12.1 \\
E & 0.634 & 0.65 & 13.1 \\
F & 0.701 & 0.61 & 1.1 \\
G & 0.802 & 0.66 & 2.1 \\
H & 0.555 & 0.69 & 7.1 \\
I & 0.666 & 0.72 & 9.1 \\
\bottomrule
\end{tabular}
\end{table}
"""


def test_tex_table_cells_and_context():
    (t,) = tex_tables.tables(TABLE)
    assert t.grid.label == "tab:res" and t.grid.caption.startswith("Results on all data")
    assert t.grid.cells[1] == ["A", "0.912", "0.81 ± 0.02", "1.5e-3"]
    assert t.grid.cells[2][3] == "3.4 × 10^-3"
    assert t.grid.cells[3][:2] == ["C merged", ""]           # \multicolumn{2} keeps the columns aligned
    assert t.grid.cells[3][3] == "1\u2009234.5"
    seqs, n = tex_tables.extract_text(TABLE, "p/main.tex", {"arxiv_id": "p"})
    assert n == 1 and all(s.provenance.source_kind == "tex_table" for s in seqs)
    by = {(s.provenance.family, s.provenance.extra["part"]): s for s in seqs}
    acc = by[("Acc", "value")]
    assert acc.values[0] == 0.912 and acc.precision == 0.0005 and len(acc) == 8
    assert by[("Time", "value")].values[2] == 1234.5
    assert ("F1", "second") not in by       # only 3 of 9 cells carry a ± part: under half, so no SD column
    assert acc.provenance.extra["arxiv_id"] == "p" and acc.provenance.extra["line"] == 5


def test_tex_comments_and_escaped_percent():
    assert tex_tables.strip_comments("a \\% b % gone\nc") == "a \\% b \nc"
    assert tex_tables.cell_text(r"$12.5\%$") == "12.5%"


def test_nested_tabular_is_its_own_table():
    tex = "\\begin{tabular}{cc} a & \\begin{tabular}{c} 1 \\\\ 2 \\end{tabular} \\\\ b & c \\end{tabular}"
    tabs = tex_tables.tables(tex)
    assert [t.env for t in tabs] == ["tabular", "tabular"]
    assert tabs[0].grid.cells == [["a", ""], ["b", "c"]]        # the nested table is blanked in its parent
    assert tabs[1].grid.cells == [["1"], ["2"]]


def _coords(values):
    return " ".join(f"({i},{v:.4f})" for i, v in enumerate(values))


def test_tex_plot_coordinates_inline_tables_and_files():
    np.random.seed(42)
    y = np.random.normal(0, 1, 12)
    tex = (r"\begin{tikzpicture}\begin{axis}"
           r"\addplot+[only marks] coordinates {" + _coords(y) + "};\n\\addlegendentry{measured}\n"
           r"\addplot table [x=a, y=b] {data/run1.dat};" "\n"
           r"\addplot table {" "\nx y\n" + "\n".join(f"{i} {v:.6f}" for i, v in enumerate(y[::-1])) + "\n};\n"
           r"\end{axis}\end{tikzpicture}")
    seqs, info = tex_plots.extract_text(tex, "p/fig.tex")
    assert info["coordinate_lists"] == 1 and info["inline_tables"] == 1 and info["table_files"] == ["data/run1.dat"]
    ys = [s for s in seqs if s.provenance.family == "measured y"]
    assert len(ys) == 1 and np.allclose(ys[0].values, np.round(y, 4)) and ys[0].precision == 0.00005
    assert len(ys[0].provenance.extra["other_axis"]) == 12          # x positions, for the jitter test
    assert not any(s.provenance.axis == "x" for s in seqs)          # 0, 1, 2, ... is monotone: dropped
    col = [s for s in seqs if s.provenance.family.endswith(" y") and s.provenance.axis == "column"]
    assert len(col) == 1 and np.allclose(col[0].values, np.round(y[::-1], 6))


def test_gnuplot_tikz_marks():
    pts = "\n".join(f"\\gppoint{{gp mark 7}}{{({i * 0.37:.3f},{v:.3f})}}" for i, v in
                    enumerate(np.random.default_rng(1).normal(size=10)))
    seqs, info = tex_plots.extract_text(pts, "p/g.tex")
    assert info["gnuplot_marks"] == 10
    assert {s.provenance.axis for s in seqs} == {"y"}


def test_harvest_links_and_seeds():
    tex = (r"Code: \url{https://github.com/someone/proj}. Data at https://zenodo.org/records/123. "
           r"We used random seed 42 throughout.")
    links, seeds = arxiv_src.harvest([tex], ["np.random.seed(7)\nx = rng(3)\ntorch.manual_seed(1234)"])
    assert "https://github.com/someone/proj" in links and any("zenodo.org" in l for l in links)
    got = {(s["seed"], s["where"]) for s in seeds}
    assert {(42, "tex"), (7, "code"), (1234, "code")} <= got


def test_row_major_blocks_restore_draw_order():
    from rngdetect.sources.interleave import blocks
    np.random.seed(42)
    m = np.random.normal(size=(50, 3))
    num = np.vstack([np.full(3, np.nan), m])                    # a header row first
    num = np.column_stack([np.arange(51.0), num])               # an index column on the left
    got = {(a, b): (i0, v) for a, b, i0, v in blocks(num)}
    i0, v = got[(1, 3)]
    np.random.seed(42)
    assert i0 == 1 and np.array_equal(v, np.random.normal(size=150))
    assert (0, 1) in got                                        # with the index column: offered, cannot match


def test_tex_table_row_major_sequences():
    np.random.seed(5)
    m = np.random.normal(size=(6, 3))
    tex = ("\\begin{tabular}{lccc}\nobs & a & b & c \\\\\n" +
           "\n".join(f"{i} & " + " & ".join(f"{x:.4f}" for x in r) + " \\\\" for i, r in enumerate(m)) +
           "\n\\end{tabular}")
    seqs, _ = tex_tables.extract_text(tex, "p/t.tex")
    rm = [s for s in seqs if s.provenance.axis == "row-major" and s.provenance.extra["col"] == 2
          and s.provenance.extra["col_last"] == 4]
    assert len(rm) == 1 and np.allclose(rm[0].values, np.round(m.reshape(-1), 4)) and rm[0].precision == 0.00005
    assert rm[0].provenance.extra["rows"] == [2, 3, 4, 5, 6, 7]


def test_mat_with_matlab_object_falls_back_to_loadmat(tmp_path, monkeypatch):
    import scipy.io
    from rngdetect.sources import tabular
    f = tmp_path / "x.mat"
    scipy.io.savemat(f, {"X": np.random.default_rng(0).normal(size=(30, 1)), "lab": np.array(["a", "b"])})

    def broken(*a, **k):                     # what scipy raises for files holding MATLAB objects
        raise TypeError("'NoneType' object is not iterable")
    monkeypatch.setattr(scipy.io, "whosmat", broken)
    frames = tabular._read_mat(f, None)
    assert list(frames) == ["X"] and frames["X"].shape == (30, 1)


# ------------------------------------------------------------------ runner on a tiny Parquet shard
def _rowmajor_csv():
    """X1..X3 = np.random.seed(11) normal(size=(60, 3)) filled row by row, then two other columns."""
    np.random.seed(11)
    x = np.random.normal(size=(60, 3))
    y = np.random.default_rng(99).normal(size=60)              # seed 99 is not in the test index
    return "X1,X2,X3,Y,D\n" + "\n".join(",".join(repr(float(v)) for v in (*r, y[i], i % 2)) for i, r in enumerate(x))


def _shard(path):
    import duckdb
    np.random.seed(7)
    fine = np.random.normal(50, 10, 40)                    # 6 decimals in a TeX table: fingerprint stage
    np.random.seed(42)
    plotted = np.random.normal(0, 1, 30)                   # pgfplots coordinates, 4 decimals
    np.random.seed(3)
    dat = np.random.uniform(0, 1, 40)                      # a .dat data file read by a plot
    real = np.random.default_rng(99).normal(5, 1, 30)      # not in the index
    t1 = ("\\begin{tabular}{cc}\nid & x \\\\ \\hline\n" +
          "\n".join(f"{i} & {v:.6f} \\\\" for i, v in enumerate(fine)) + "\n\\end{tabular}")
    t2 = r"\addplot coordinates {" + _coords(plotted) + "};"
    t3 = r"\addplot table {d/run.dat};"
    t4 = ("\\begin{tabular}{cc}\n" + "\n".join(f"{i} & {v:.2f} \\\\" for i, v in enumerate(real)) + "\n\\end{tabular}")
    rows = [("1111.0001", "main.tex", t1.encode()), ("1111.0001", "fig.png", b"\x89PNG"),
            ("1111.0002", "main.tex", t2.encode()),
            ("1111.0003", "main.tex", t3.encode()),
            ("1111.0003", "d/run.dat", ("x y\n" + "\n".join(f"{i} {v:.8f}" for i, v in enumerate(dat))).encode()),
            ("1111.0004", "main.tex", (t4 + " see https://github.com/a/b, seed = 5").encode()),
            ("1111.0005", "data.csv", _rowmajor_csv().encode())]
    con = duckdb.connect()
    con.execute("CREATE TABLE t (paper_id VARCHAR, version VARCHAR, kind VARCHAR, source VARCHAR, path VARCHAR, "
                "size BIGINT, sha256 VARCHAR, content BLOB)")
    for pid, p, c in rows:
        con.execute("INSERT INTO t VALUES (?, NULL, 'source', 'test', ?, ?, ?, ?)",
                    [pid, p, len(c), hashlib.sha256(c).hexdigest(), c])
    con.execute(f"COPY t TO '{path}' (FORMAT PARQUET)")
    con.close()


def test_runner_finds_seeded_tables_plots_and_files(small_index_dir, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _shard(corpus / "train-00000-of-00001.parquet")
    use_gpu = gpu.available()
    tot = arxiv_src.run(tmp_path / "out", corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu,
                        nice=0, log=lambda *a: None)
    assert tot["articles"] == 5 and tot["errors"] == 0
    hits = [json.loads(l) for l in (tmp_path / "out/src/train-00000.jsonl").read_text().splitlines()]
    found = {(h["context"]["arxiv_id"], h["source_kind"], h["seed"]) for h in hits}
    assert ("1111.0001", "tex_table", 7) in found
    assert ("1111.0003", "tabular", 3) in found
    if use_gpu:
        assert ("1111.0002", "tex_plot", 42) in found
    assert not any(h["context"]["arxiv_id"] == "1111.0004" for h in hits)
    rm = [h for h in hits if h["context"]["arxiv_id"] == "1111.0005"]
    assert rm and all(h["axis"] == "row-major" and h["seed"] == 11 for h in rm)
    assert any(h["context"]["cells"].startswith("cols 1-3 row-major") for h in rm)
    t = next(h for h in hits if h["source_kind"] == "tex_table")
    assert t["file"] == "1111.0001/main.tex" and t["context"]["line"] == 1
    man = {m["arxiv_id"]: m for m in map(json.loads, (tmp_path / "out/manifest/train-00000.jsonl").read_text().splitlines())}
    assert man["1111.0003"]["table_files"] == ["d/run.dat"] and man["1111.0003"]["data_files"] == 1
    assert man["1111.0004"]["links"] == ["https://github.com/a/b"]
    assert man["1111.0004"]["seeds"][0]["seed"] == 5
    tot2 = arxiv_src.run(tmp_path / "out", corpus, jobs=1, index_dir=small_index_dir, margin=10.0, gpu=use_gpu,
                         nice=0, log=lambda *a: None)
    assert tot2["shards"] == 0
