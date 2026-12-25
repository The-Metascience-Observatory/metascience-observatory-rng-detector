"""The corpus pipeline over a folder of paper folders (rngdetect fileset)."""

import json

import numpy as np
import pytest

from rngdetect.corpus import fileset
from rngdetect.match import evidence


@pytest.fixture(autouse=True)
def _restore_margin():
    """run_units sets the process-wide evidence margin; later test modules expect the default."""
    old = evidence.MARGIN_BITS
    yield
    evidence.set_margin(old)


def _csv(path, seed, n=60, cols=1):
    np.random.seed(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = np.round(np.random.normal(50, 8, (n, cols)), 3)
    path.write_text("\n".join(",".join(["id"] + [f"v{j}" for j in range(cols)]) if i < 0 else
                              ",".join([str(i)] + [str(x) for x in m[i]]) for i in range(-1, n)) + "\n")


def test_list_files_skips_bookkeeping_and_review_folders(tmp_path):
    root = tmp_path / "proj"
    _csv(root / "10.1--a" / "data" / "Study 1.csv", 1)
    _csv(root / "10.1--b" / "Study 1.csv", 2)
    _csv(root / "10.1--b" / "forensic_review_rng" / "x.csv", 3)
    _csv(root / "top_level_bookkeeping.csv", 4)
    (root / "10.1--b" / "notes.json").write_text("{}")
    got = fileset.list_files([root])
    assert [(p, f.name) for p, f in got] == [("10.1--a", "Study 1.csv"), ("10.1--b", "Study 1.csv")]
    assert fileset.list_files([root], {".json"}) == [("10.1--b", root / "10.1--b" / "notes.json")]


def test_runner_finds_seeded_columns_per_paper_and_resumes(small_index_dir, tmp_path):
    root = tmp_path / "proj"
    _csv(root / "10.1--a" / "data" / "Study 1.csv", 42)
    _csv(root / "10.1--b" / "Study 1.csv", 7)                 # same basename, another paper
    noise = np.random.default_rng(31337)                       # a seed outside the test index
    (root / "10.1--c").mkdir()
    (root / "10.1--c" / "real.csv").write_text("x\n" + "\n".join(str(round(v, 3)) for v in noise.normal(0, 1, 60)) + "\n")
    out = tmp_path / "run"
    logs = []
    tot = fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0, log=logs.append)
    assert tot["shards"] == 3 and tot["errors"] == 0
    hits = [json.loads(l) for f in sorted((out / "files").glob("*.jsonl")) for l in f.read_text().splitlines()]
    assert {(h["context"]["paper"], h["seed"]) for h in hits if h["tier"] == 1} == {("10.1--a", 42), ("10.1--b", 7)}
    assert all(h["context"]["file"].endswith("Study 1.csv") for h in hits)
    assert len(list((out / "files").glob("*.done"))) == 3
    # a new file appears: only it is screened on the rerun
    _csv(root / "10.1--c" / "added.csv", 3)
    tot2 = fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0, log=logs.append)
    assert tot2["shards"] == 1 and tot2["hits"] == 1
    # a run in a new folder skips what the old folder finished (2026-12-18: the archive screen's folder was full)
    _csv(root / "10.1--c" / "added2.csv", 5)
    out2 = tmp_path / "run2"
    tot3 = fileset.run(out2, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0,
                       log=logs.append, done_from=[out])
    assert tot3["shards"] == 1 and tot3["hits"] == 1
    assert [f.name.split(".")[0] for f in (out2 / "files").glob("*.done")] == ["added2"]


def test_unreadable_file_is_recorded_not_fatal(small_index_dir, tmp_path):
    root = tmp_path / "proj"
    (root / "10.1--a").mkdir(parents=True)
    (root / "10.1--a" / "broken.xlsx").write_bytes(b"not a workbook")
    out = tmp_path / "run"
    tot = fileset.run(out, [root], jobs=1, index_dir=small_index_dir, margin=30, gpu=False, nice=0, log=lambda *a: None)
    (st,) = [json.loads(f.read_text()) for f in (out / "files").glob("*.stats.json")]
    assert tot["hits"] == 0 and st["sequences"] == 0


def test_list_cache_keeps_names_with_tabs_and_newlines(tmp_path):
    """File names unpacked from archives can hold tabs, newlines and carriage returns; the cached
    list (JSON lines) gives them back intact, and an older tab-separated cache is read and converted."""
    root = tmp_path / "root"
    names = ["plain.txt", "Fig S1 for\r\n Patients.pdf", "a\tb::high.txt", "log\n\n2 removed.txt"]
    for n in names:
        (root / "PMC1.1").mkdir(parents=True, exist_ok=True)
        (root / "PMC1.1" / n).write_text("x" * len(n))
    out = tmp_path / "out"
    exts = {".txt", ".pdf"}
    first = fileset._listed_with_sizes(out, [root], exts)
    again = fileset._listed_with_sizes(out, [root], exts)
    assert sorted(f.name for _, f, _ in first) == sorted(names)
    assert again == first and all(f.stat().st_size == n for _, f, n in again)
    cache = next((out / "file_lists").glob("*.jsonl"))
    legacy = cache.with_suffix(".tsv")
    with open(legacy, "w", newline="") as fh:
        fh.writelines(f"{p}\t{f}\t{n}\n" for p, f, n in first)
    cache.unlink()
    assert fileset._listed_with_sizes(out, [root], exts) == first
    assert cache.exists()


def test_done_and_fault_markers_come_from_one_listing(tmp_path):
    """A restart finds finished and GPU-faulted units by listing the folder once (2026-12-17: a
    per-unit lookup over millions of units held the archive screen for 1-2 hours after a restart)."""
    from rngdetect.corpus.europepmc import _markers
    for name in ("a.csv.1ce2ecae.done", "a.csv.1ce2ecae.jsonl", "a.csv.1ce2ecae.stats.json",
                 "b.txt.38a5d9ef.gpu_faults", "c.done.txt.ff.done"):
        (tmp_path / name).write_text("1")
    done, faulted = _markers(tmp_path)
    assert done == {"a.csv.1ce2ecae", "c.done.txt.ff"}
    assert faulted == {"b.txt.38a5d9ef"}
