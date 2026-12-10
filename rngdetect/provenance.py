"""What produced a result: version, code hash, index fingerprint, and when it ran.

A result that cannot say what produced it cannot be checked by a second reader,
and a file date is not a run date (it moves whenever a folder syncs). Every
screening result therefore carries `analysed_at` taken when the file was
screened, the package version, a hash of the package source (it covers
uncommitted edits, which a commit id would not), and a fingerprint of the
stream index the matches were searched against.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from . import __version__

_PKG = Path(__file__).resolve().parent


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=1)
def code_sha256() -> str:
    """sha256 over every .py file of the package, in path order."""
    h = hashlib.sha256()
    for p in sorted(_PKG.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(_PKG)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def index_fingerprint(index_dir: str) -> dict:
    """Seeds, stream specs and lengths of the index the matches came from."""
    meta = json.loads((Path(index_dir) / "meta.json").read_text())
    specs = sorted({s["spec"] for s in meta.get("streams", [])})
    seeds = meta.get("seeds") or []
    digest = hashlib.sha256(json.dumps({"specs": specs, "seeds": seeds,
                                        "raw_length": meta.get("raw_length")},
                                       sort_keys=True).encode()).hexdigest()
    return {"n_streams": meta.get("n_streams"), "n_seeds": len(seeds),
            "stream_specs": specs, "raw_length": meta.get("raw_length"),
            "fingerprint_sha256": digest[:16]}


def stamp(index_dir: str | None = None) -> dict:
    out = {"rngdetect_version": __version__, "code_sha256": code_sha256()[:16]}
    out["tool"] = tool_stamp()   # tool-stamp/1: the full commit and code hash
    if index_dir:
        try:
            out["index"] = index_fingerprint(str(index_dir))
        except (OSError, ValueError) as e:
            out["index"] = {"error": f"{type(e).__name__}: {e}"}
    return out


# --- tool-stamp/1 -----------------------------------------------------------
# The same block in every Observatory tool; the specification is
# forensic-metascience-ai-toolkit/docs/tool_stamp.md.

TOOL_NAME = "rngdetect"
TOOL_STAMP_SCHEMA = "tool-stamp/1"


def package_sha256(package_dir=None) -> str:
    """sha256 over every .py file of the package, in path order: relative path, NUL, bytes."""
    import hashlib
    from pathlib import Path as _Path

    root = _Path(package_dir or _Path(__file__).resolve().parent)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(root)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def _stamp_git(package_dir, *args):
    import subprocess

    try:
        proc = subprocess.run(["git", "-C", str(package_dir), *args],
                              capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def fresh_tool_stamp() -> dict:
    """The stamp computed now (`tool_stamp()` caches it for the process)."""
    from pathlib import Path as _Path

    pkg = _Path(__file__).resolve().parent
    commit = _stamp_git(pkg, "rev-parse", "HEAD")
    status = _stamp_git(pkg, "status", "--porcelain", "--", ".") if commit else None
    try:
        code = package_sha256(pkg)
    except OSError:
        code = None
    return {
        "schema": TOOL_STAMP_SCHEMA,
        "tool": TOOL_NAME,
        "version": __version__,
        "git_commit": commit if commit and len(commit) in (40, 64) else None,
        "git_dirty": "unknown" if status is None else bool(status),
        "code_sha256": code,
    }


_TOOL_STAMP: dict | None = None


def tool_stamp() -> dict:
    """Which code this process is running, as `tool-stamp/1`. Computed once per process,
    so a long run reports the code it loaded, not an edit made while it ran."""
    global _TOOL_STAMP
    if _TOOL_STAMP is None:
        _TOOL_STAMP = fresh_tool_stamp()
    return dict(_TOOL_STAMP)
