"""`tool-stamp/1` (forensic-metascience-ai-toolkit/docs/tool_stamp.md): every Observatory tool
says which code produced a result in the same shape, with a full commit and a code hash."""
import re

from rngdetect.provenance import tool_stamp, fresh_tool_stamp, package_sha256, __version__


def test_shape():
    s = tool_stamp()
    assert list(s) == ["schema", "tool", "version", "git_commit", "git_dirty", "code_sha256"]
    assert s["schema"] == "tool-stamp/1"
    assert s["tool"] == "rngdetect"
    assert s["version"] == __version__
    assert s["git_commit"] is None or re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", s["git_commit"])
    assert s["git_dirty"] in (True, False, "unknown")
    assert re.fullmatch(r"[0-9a-f]{64}", s["code_sha256"])


def test_cached_and_copied():
    a = tool_stamp()
    a["version"] = "changed"
    assert tool_stamp()["version"] != "changed"


def test_code_hash_algorithm(tmp_path):
    import hashlib
    (tmp_path / "b").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b" / "c.py").write_bytes(b"y = 2\n")
    (tmp_path / "b" / "__pycache__").mkdir()
    (tmp_path / "b" / "__pycache__" / "c.py").write_bytes(b"ignored")
    (tmp_path / "notes.md").write_bytes(b"ignored")
    want = hashlib.sha256(b"a.py\0x = 1\nb/c.py\0y = 2\n").hexdigest()
    assert package_sha256(tmp_path) == want


def test_outside_a_checkout(monkeypatch):
    import rngdetect.provenance as m
    monkeypatch.setattr(m, "_stamp_git", lambda *a: None)
    s = fresh_tool_stamp()
    assert s["git_commit"] is None and s["git_dirty"] == "unknown"


def test_screening_stamp_carries_the_tool_stamp():
    from rngdetect.provenance import stamp, code_sha256
    s = stamp()
    assert s["tool"]["code_sha256"] == code_sha256()   # one algorithm, so the two hashes agree
    assert s["code_sha256"] == code_sha256()[:16]


def test_one_version():
    """pyproject.toml and __init__ must agree (the number is declared in both)."""
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1) == __version__


def test_export_records_the_screening_code_not_the_exporter():
    from rngdetect.report.workbench import screening_tools
    new = {"schema": "tool-stamp/1", "tool": "rngdetect", "version": "0.2.0", "git_commit": "a" * 40,
           "git_dirty": False, "code_sha256": "b" * 64}
    results = [{"provenance": {"tool": new}}, {"provenance": {"tool": new}},
               {"provenance": {"rngdetect_version": "0.1.0", "code_sha256": "c" * 16}}]
    out = screening_tools(results)
    assert out[0] == {"role": "detector", **new}
    assert out[1]["version"] == "0.1.0" and out[1]["git_commit"] is None and out[1]["code_sha256"] is None
    assert len(out) == 2
