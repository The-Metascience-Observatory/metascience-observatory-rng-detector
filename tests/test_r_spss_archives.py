"""R data, SPSS and archive inputs: each must carry a seeded column through to a hit."""

import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest

from rngdetect.index.lookup import StreamIndex
from rngdetect.match.ordered import match_ordered
from rngdetect.sources import archive, registry, tabular

SEED = 42


@pytest.fixture(scope="module")
def frame():
    np.random.seed(SEED)
    score = np.random.normal(50, 10, 60)          # full doubles, as R/SPSS store them
    return pd.DataFrame({"id": np.arange(1, 61, dtype=float), "score": score,
                         "group": np.tile(["a", "b"], 30), "cond": np.tile([1.0, 2.0, np.nan], 20)})


def _seed_hits(seqs, ix):
    return {(s.provenance.family, ix.seed(b.stream_id)) for s in seqs for b in match_ordered(s, ix)}


@pytest.fixture(scope="module")
def files(frame, tmp_path_factory):
    import pyreadr
    import pyreadstat
    d = tmp_path_factory.mktemp("rspss")
    out = {"rds": d / "data.rds", "rdata": d / "data.RData", "sav": d / "data.sav", "csv": d / "data.csv"}
    pyreadr.write_rds(out["rds"], frame)
    pyreadr.write_rdata(out["rdata"], frame, df_name="study1")
    pyreadstat.write_sav(frame, out["sav"])
    frame.to_csv(out["csv"], index=False)
    out["zip"] = d / "bundle.zip"
    with zipfile.ZipFile(out["zip"], "w") as zf:
        zf.write(out["sav"], "Study 1/data.sav")
        zf.write(out["csv"], "../../escape.csv")              # hostile name: still only read, never written
        zf.writestr("__MACOSX/Study 1/._data.sav", b"junk")
        zf.writestr("notes.docx", b"not read")
    out["nested"] = d / "outer.zip"
    with zipfile.ZipFile(out["nested"], "w") as zf:
        zf.write(out["zip"], "inner/bundle.zip")
    return out


@pytest.mark.parametrize("kind,sheet", [("rds", ""), ("rdata", "study1"), ("sav", "")])
def test_r_and_spss_columns(files, kind, sheet, small_index_dir):
    seqs = registry.extract(files[kind])
    labels = {s.provenance.family for s in seqs}
    assert "score" in labels and "group" not in labels            # names from the file; strings dropped
    assert all(s.provenance.locator == (f"sheet {sheet}" if sheet else "") for s in seqs)
    assert ("score", SEED) in _seed_hits(seqs, StreamIndex(small_index_dir))


def test_sequence_cells_on_r_data(files, frame):
    cells = tabular.sequence_cells(files["rds"], "", "col 2")
    assert [v for _, _, v in cells] == list(frame["score"])
    assert cells[0][:2] == (0, 1)


def test_nullable_integer_columns():
    s = pd.Series([1, None, 3], dtype="Int32")
    out = tabular._to_float(s)
    assert out.iloc[0] == 1.0 and np.isnan(out.iloc[1])


def test_zip_members(files, small_index_dir):
    archive.SKIPPED.clear()
    seqs = registry.extract(files["zip"])
    refs = {s.provenance.file for s in seqs}
    assert refs == {f"{files['zip']}::Study 1/data.sav", f"{files['zip']}::../../escape.csv"}
    assert not (files["zip"].parent.parent / "escape.csv").exists()
    assert ("score", SEED) in _seed_hits(seqs, StreamIndex(small_index_dir))
    assert all(s.provenance.extra["archive"] == str(files["zip"]) for s in seqs)


def test_nested_zip_and_local_path(files, frame):
    seqs = registry.extract(files["nested"])
    ref = f"{files['nested']}::inner/bundle.zip::Study 1/data.sav"
    assert ref in {s.provenance.file for s in seqs}
    p = archive.local_path(ref)
    assert p.exists() and p.read_bytes() == files["sav"].read_bytes()
    cells = tabular.sequence_cells(ref, "", "col 2")
    assert [v for _, _, v in cells] == list(frame["score"])


def test_size_cap(files, monkeypatch):
    monkeypatch.setattr(archive, "MAX_MEMBER_BYTES", 100)
    archive.SKIPPED.clear()
    assert registry.extract(files["zip"]) == []
    # notes.docx (8 bytes, not a real Word file) is under the cap and is reported as unreadable
    assert {why for _, why in archive.SKIPPED} == {"too large", "reader failed: PackageNotFoundError"}


def test_lying_header_size_is_caught(tmp_path):
    big = tmp_path / "x.zip"
    with zipfile.ZipFile(big, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.csv", b"1,2\n" * 10000)
    with pytest.raises(archive._TooBig):
        archive._copy_member(big, "a.csv", tmp_path / "out.csv", 1000)


def test_depth_limit(files, tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "MAX_DEPTH", 1)
    archive.SKIPPED.clear()
    assert registry.extract(files["nested"]) == []
    assert archive.SKIPPED and archive.SKIPPED[0][1] == "nested too deep"


def test_rar_listing_parse(monkeypatch, tmp_path):
    listing = b"""UNRAR 7.00 freeware

Archive: x.rar
Details: RAR 5

        Name: Study 1/data.sav
        Type: File
        Size: 2048

        Name: Study 1
        Type: Directory

        Name: Study 2/secret.csv
        Type: File
        Size: 10
       Flags: encrypted
"""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, listing, b""))
    ms = archive.members(tmp_path / "x.rar")
    assert [(m.name, m.size, m.encrypted) for m in ms] == [("Study 1/data.sav", 2048, False),
                                                           ("Study 2/secret.csv", 10, True)]


# --- SPSS portable, Stata, SAS, MATLAB --------------------------------------------------------

@pytest.fixture(scope="module")
def stat_files(frame, tmp_path_factory):
    import pyreadstat
    d = tmp_path_factory.mktemp("stat")
    num = frame[["id", "score", "cond"]]
    out = {"por": d / "data.por", "dta": d / "data.dta", "xpt": d / "data.xpt"}
    pyreadstat.write_por(num, out["por"])
    pyreadstat.write_dta(frame, out["dta"])
    pyreadstat.write_xport(num, out["xpt"])
    return out


@pytest.mark.parametrize("kind", ["por", "dta", "xpt"])
def test_stat_formats(stat_files, kind, small_index_dir):
    seqs = registry.extract(stat_files[kind])
    labels = {s.provenance.family.lower() for s in seqs}       # .por upper-cases variable names
    assert "score" in labels
    assert ("score", SEED) in {(f.lower(), s) for f, s in _seed_hits(seqs, StreamIndex(small_index_dir))}


def test_sas7bdat_dispatch(frame, tmp_path, monkeypatch):
    # pyreadstat cannot write .sas7bdat, so check the dispatch and the call it makes
    import pyreadstat
    seen = {}

    def fake(path, **kw):
        seen.update(kw, path=path)
        return frame, None
    monkeypatch.setattr(pyreadstat, "read_sas7bdat", fake)
    f = tmp_path / "x.sas7bdat"
    f.write_bytes(b"")
    sheets = tabular._read(f, max_rows=10)
    assert seen["row_limit"] == 10 and "apply_value_formats" not in seen
    assert sheets[""].attrs["header"][1] == "score" and len(sheets[""]) == 10


@pytest.fixture(scope="module")
def mat_files(frame, tmp_path_factory):
    import h5py
    import scipy.io
    d = tmp_path_factory.mktemp("mat")
    score = frame["score"].to_numpy()
    out = {"v5": d / "v5.mat", "v73": d / "v73.mat"}
    m = np.column_stack([np.arange(60.0), score])                 # score in column 2
    scipy.io.savemat(out["v5"], {"row": score[None, :], "M": m, "S": {"inner": score[:, None]},
                                 "C": np.array([score, "text"], dtype=object), "label": "abc"})
    with h5py.File(out["v73"], "w") as f:                          # MATLAB writes the transpose
        f["M"] = m.T
        f.create_group("S")["inner"] = score[None, :]
    return out


def test_mat_v5(mat_files, small_index_dir):
    seqs = registry.extract(mat_files["v5"])
    sheets = {s.provenance.locator for s in seqs}
    assert {"sheet row", "sheet M", "sheet S.inner", "sheet C{1}"} <= sheets
    fams = {(s.provenance.locator, s.provenance.family) for s in seqs}
    assert ("sheet M", "M(:,2)") in fams and ("sheet row", "row") in fams
    hits = {(s.provenance.locator, ix_seed) for s in seqs
            for ix_seed in [StreamIndex(small_index_dir).seed(b.stream_id) for b in match_ordered(s, StreamIndex(small_index_dir))]}
    assert {("sheet row", SEED), ("sheet M", SEED), ("sheet S.inner", SEED)} <= hits


def test_mat_v73(mat_files, frame):
    sheets = tabular._read(mat_files["v73"])
    assert set(sheets) == {"M", "S.inner"}
    assert list(sheets["M"].iloc[:, 1]) == list(frame["score"])
    assert list(sheets["S.inner"].iloc[:, 0]) == list(frame["score"])


def test_mat_size_cap(mat_files, monkeypatch):
    monkeypatch.setattr(tabular, "MAT_MAX_ELEMENTS", 100)
    assert "M" not in tabular._read(mat_files["v5"]) and "row" in tabular._read(mat_files["v5"])


# --- more archive formats ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def more_archives(files, tmp_path_factory):
    import gzip
    import shutil
    import tarfile
    d = tmp_path_factory.mktemp("arc2")
    out = {}
    for name, mode in (("t.tar", "w"), ("t.tar.gz", "w:gz"), ("t.tgz", "w:gz")):
        out[name] = d / name
        with tarfile.open(out[name], mode) as tf:
            tf.add(files["sav"], "Study 1/data.sav")
            link = tarfile.TarInfo("evil.csv")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tf.addfile(link)
    out["csv.gz"] = d / "data.csv.gz"
    with open(files["csv"], "rb") as src, gzip.open(out["csv.gz"], "wb") as dst:
        shutil.copyfileobj(src, dst)
    out["outer.zip"] = d / "outer.zip"
    with zipfile.ZipFile(out["outer.zip"], "w") as zf:
        zf.write(out["t.tar.gz"], "inner/t.tar.gz")
        zf.write(out["csv.gz"], "inner/data.csv.gz")
    if shutil.which("7z"):
        out["7z"] = d / "t.7z"
        subprocess.run(["7z", "a", "-bd", str(out["7z"]), "data.sav"], cwd=files["sav"].parent,
                       check=True, capture_output=True)
    return out


@pytest.mark.parametrize("name,member", [("t.tar", "Study 1/data.sav"), ("t.tar.gz", "Study 1/data.sav"),
                                         ("t.tgz", "Study 1/data.sav"), ("csv.gz", "data.csv"),
                                         ("7z", "data.sav")])
def test_more_archives(more_archives, name, member, small_index_dir):
    if name not in more_archives:
        pytest.skip("7z not installed")
    archive.SKIPPED.clear()
    seqs = registry.extract(more_archives[name])
    assert {s.provenance.file for s in seqs} == {f"{more_archives[name]}::{member}"}
    assert ("score", SEED) in _seed_hits(seqs, StreamIndex(small_index_dir))
    p = archive.local_path(f"{more_archives[name]}::{member}")
    assert p.exists() and p.stat().st_size > 0


def test_tar_and_gz_nested_in_zip(more_archives):
    seqs = registry.extract(more_archives["outer.zip"])
    z = more_archives["outer.zip"]
    assert {s.provenance.file for s in seqs} == {f"{z}::inner/t.tar.gz::Study 1/data.sav",
                                                 f"{z}::inner/data.csv.gz::data.csv"}


def test_tar_links_are_not_followed(more_archives):
    assert [m.name for m in archive.members(more_archives["t.tar"])] == ["Study 1/data.sav"]


def test_7z_encrypted_member_skipped(files, tmp_path):
    import shutil
    if not shutil.which("7z"):
        pytest.skip("7z not installed")
    enc = tmp_path / "enc.7z"
    subprocess.run(["7z", "a", "-bd", "-psecret", str(enc), "data.sav"], cwd=files["sav"].parent,
                   check=True, capture_output=True)
    archive.SKIPPED.clear()
    assert registry.extract(enc) == []
    assert archive.SKIPPED == [(f"{enc}::data.sav", "encrypted")]


def test_xlsb_goes_to_calamine(tmp_path, monkeypatch):
    # No writer for .xlsb exists here; check that it is registered and read with calamine
    f = tmp_path / "book.xlsb"
    f.write_bytes(b"PK\x03\x04" + b"\0" * 100)
    seen = {}
    monkeypatch.setattr(pd, "read_excel", lambda p, **kw: seen.update(kw) or {"Sheet1": pd.DataFrame()})
    tabular._read(f)
    assert seen["engine"] == "calamine" and ".xlsb" in registry.SUPPORTED
