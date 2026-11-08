"""What produced a result: version, code hash, index fingerprint, and when it ran.

A result that cannot say what produced it cannot be checked by a second reader,
and a file date is not a run date (it moves whenever a folder syncs). Every
screening result therefore carries `analysed_at` taken when the file was
screened, the package version, a hash of the package source (this checkout is
not a git repository, so there is no commit to cite), and a fingerprint of the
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
    if index_dir:
        try:
            out["index"] = index_fingerprint(str(index_dir))
        except (OSError, ValueError) as e:
            out["index"] = {"error": f"{type(e).__name__}: {e}"}
    return out
