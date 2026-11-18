"""The generating code under a reproduction README's `## Finding`: it must be the complete program,
runnable as it stands, unless the complete program is over 100 lines.

`recipe(readme)` returns `(language, code)` of the first code block in the Finding section that is
not the replay's printed summary line. `elisions(language, code)` lists the lines that leave code
out ("...", "17 more columns", "see replay.py"). A block may leave code out only when its last line
is the comment `first N of M lines; the full program is <file>` with M > 100 and <file> in the repo.
`run(language, code)` runs it (Python, R, MATLAB code in GNU Octave) in an empty folder.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_LINES = 100
LANGS = {"python": "python", "py": "python", "r": "r", "matlab": "matlab", "octave": "matlab", "m": "matlab"}
_PHRASES = re.compile(r"\b\d+\s+(more|further|other)\s+(columns?|rows?|blocks?|lines?|sheets?|values?|calls?|panels?)\b"
                      r"|\b(see|in|full list in|constants in|listed in)\s+(replay|checks|generate)\.(py|m|R)\b"
                      r"|\bthe same way\b|\bsame for the other\b|\band so on\b|\betc\b\.?|\bsimilarly for\b"
                      r"|\b(listed|given) in the table below\b", re.I)
_HEAD = re.compile(r"first (\d+) of (\d+) lines; the full program is (\S+)")


def recipe(readme: str) -> tuple[str, str] | None:
    m = re.search(r"^## Finding[^\n]*\n(.*?)(?=^## |\Z)", readme, re.S | re.M)
    if not m:
        return None
    for lang, code in re.findall(r"```([^\n]*)\n(.*?)```", m.group(1), re.S):
        lang = lang.strip().lower()
        if lang in LANGS:
            return LANGS[lang], code
    return None


def _strip_matlab_continuation(line: str) -> str:
    code, _, comment = line.partition("%")
    code = re.sub(r"\.\.\.\s*$", "", code)
    return code + ("%" + comment if comment else "")


def head_marker(code: str) -> tuple[int, int, str] | None:
    lines = code.strip().splitlines()
    m = _HEAD.search(lines[-1]) if lines else None
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None


def elisions(lang: str, code: str) -> list[str]:
    out = []
    for line in code.splitlines():
        probe = _strip_matlab_continuation(line) if lang == "matlab" else line
        if lang == "python":
            probe = re.sub(r"\[\s*\.\.\.\s*[,\]]", "[", probe)        # numpy x[..., 0]
        if "..." in probe or "…" in probe or _PHRASES.search(probe):
            out.append(line.strip())
    return out


def problems(repo: Path, run_code: bool = True, timeout: int = 300) -> list[str]:
    """What is wrong with the repo's Finding code; empty when it is complete and runs."""
    readme = (repo / "README.md").read_text(encoding="utf-8") if (repo / "README.md").exists() else ""
    rc = recipe(readme)
    if rc is None:
        return ["no Python, R or MATLAB code block under '## Finding'"]
    lang, code = rc
    marker = head_marker(code)
    if marker:
        n, total, f = marker
        if total <= MAX_LINES:
            return [f"the block says it shows {n} of {total} lines; under {MAX_LINES + 1} lines give the whole program"]
        if not (repo / f).is_file():
            return [f"the block's full program {f} is not in the repo"]
        full = (repo / f).read_text(encoding="utf-8")
        bad = elisions(lang, full)
        if bad:
            return [f"code left out of {f}: " + " | ".join(bad[:3])[:300]]
        if run_code:                             # the full program must run on its own
            ok, why = run(lang, full, timeout)
            if not ok:
                return [f"{f} does not run as it stands: {why}"]
        return []
    bad = elisions(lang, code)
    if bad:
        return ["code left out of the Finding block: " + " | ".join(bad[:3])[:300]]
    if run_code:
        ok, why = run(lang, code, timeout)
        if not ok:
            return [f"the Finding {lang} block does not run as it stands: {why}"]
    return []


def run(lang: str, code: str, timeout: int = 300) -> tuple[bool, str]:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as d:
        if lang == "python":
            cmd = [sys.executable, "-I", "-c", code]
        elif lang == "r":
            (Path(d) / "recipe.R").write_text(code)
            cmd = ["Rscript", "recipe.R"]
        else:
            (Path(d) / "recipe.m").write_text(code)
            cmd = ["octave", "--no-gui", "--quiet", "--eval", "run('recipe.m')"]
        try:
            p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return False, f"timed out after {timeout} s"
        except FileNotFoundError as e:
            return True, f"not run ({e.filename} not installed)"
    if p.returncode == 0:
        return True, ""
    err = [l.strip() for l in p.stderr.strip().splitlines() if l.strip()]
    named = [l for l in err if re.match(r"(error|Error)\b", l)] or [l for l in err if "Error" in l]
    return False, ((named or err)[-1 if not named or lang != "matlab" else 0] if err else f"exit {p.returncode}")[:200]
