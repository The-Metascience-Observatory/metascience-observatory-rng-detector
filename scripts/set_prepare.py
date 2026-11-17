"""Prepare a folder of paper folders (an author set) for `rngdetect fileset` and `rngdetect screen`.

    python scripts/set_prepare.py PROJECT WORK_DIR

Reads PROJECT only; everything is written under WORK_DIR:

  archives/<paper>/<archive name>/...   members of every .zip / .rar / .7z in the set, extracted
                                        (member paths are checked: no absolute paths, no "..",
                                        no links; an archive over MAX_ARCHIVE_BYTES is listed, not
                                        extracted). Archive contents are untrusted data: they are
                                        only ever parsed, never run.
  archives.json                         extracted folder -> the archive it came from
  inventory.csv                         one row per file (project files and archive members):
                                        paper, path, ext, bytes, class, origin
  seed_scan.csv                         every seeding / random-number call found in code and log
                                        files: paper, file, line, language, call, seed, indexed
  summary.json                          counts by class and extension, papers by what they hold

File classes: `screen` (rngdetect reads it), `code` (scanned for seeds), `archive`, `skip`.
Rerunning is safe: archives already extracted are left alone.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

MAX_ARCHIVE_BYTES = 4_000_000_000
ARCHIVES = {".zip", ".rar", ".7z"}
CODE = {".r", ".rmd", ".sps", ".py", ".do", ".ipynb", ".sas", ".m", ".jl", ".log", ".spv", ".qmd", ".lst", ".out", ".rhistory"}

SEED_PATTERNS = [
    ("R", r"set\.seed\s*\(\s*([-+]?\d+)?"),
    ("R", r"\b(rnorm|runif|rbinom|rpois|mvrnorm|rexp|rt|rbeta|rgamma|sample)\s*\("),
    ("SPSS", r"\bSET\s+(?:SEED|MTINDEX)\s*=?\s*([-+]?\d+|RANDOM)?"),
    ("SPSS", r"\bSET\s+RNG\s*=?\s*(MT|MC)"),
    ("SPSS", r"\b(RV\.\w+|UNIFORM|NORMAL)\s*\("),
    ("Python", r"(?:np|numpy)\.random\.seed\s*\(\s*([-+]?\d+)?"),
    ("Python", r"\brandom\.seed\s*\(\s*([-+]?\d+)?"),
    ("Python", r"(?:default_rng|RandomState)\s*\(\s*([-+]?\d+)?"),
    ("Python", r"random_state\s*=\s*([-+]?\d+)"),
    ("Stata", r"^\s*set\s+seed\s+([-+]?\d+)"),
    ("MATLAB", r"\brng\s*\(\s*('default'|[-+]?\d+)?"),
]
SEED_RE = [(lang, re.compile(p, re.I)) for lang, p in SEED_PATTERNS]
LANG_EXTS = {"R": {".r", ".rmd", ".qmd", ".ipynb", ".rhistory"}, "SPSS": {".sps", ".log", ".lst", ".out"},
             "Python": {".py", ".ipynb"}, "Stata": {".do", ".log"}, "MATLAB": {".m"}}


def _safe_member(name: str) -> bool:
    p = Path(name.replace("\\", "/"))
    if not p.parts or p.is_absolute() or ".." in p.parts:
        return False
    return ":" not in p.parts[0]


def extract_archive(arc: Path, dest: Path) -> tuple[str, int]:
    """(status, members extracted). Never follows links; refuses unsafe member paths and huge archives.
    Members are written to `<dest>.partial` and the folder is renamed when the archive is done, so an
    interrupted run is extracted again instead of being taken for complete; an archive over the size
    limit leaves nothing behind to be screened."""
    if dest.exists() and any(dest.iterdir()):
        return "present", sum(1 for f in dest.rglob("*") if f.is_file())
    import shutil
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    status, n = _extract_into(arc, tmp)
    if n and status != "too_big" and tmp.is_dir():
        if dest.exists():
            dest.rmdir()                      # empty, checked above
        tmp.rename(dest)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        n = 0
    return status, n


def _extract_into(arc: Path, dest: Path) -> tuple[str, int]:
    suf = arc.suffix.lower()
    if suf == ".zip":
        try:
            with zipfile.ZipFile(arc) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if sum(i.file_size for i in infos) > MAX_ARCHIVE_BYTES:
                    return "too_big", 0
                n = 0
                for i in infos:
                    if not _safe_member(i.filename) or (i.external_attr >> 16) & 0o170000 == 0o120000:
                        continue
                    out = dest / i.filename
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(i) as src, open(out, "wb") as dst:
                        while chunk := src.read(1 << 20):
                            dst.write(chunk)
                    n += 1
                return "extracted", n
        except Exception as e:  # noqa: BLE001
            return f"error ({type(e).__name__}: {e})"[:200], 0
    tool = ["unrar", "lb", str(arc)] if suf == ".rar" else ["7z", "l", "-ba", "-slt", str(arc)]
    try:
        listing = subprocess.run(tool, capture_output=True, text=True, timeout=120).stdout
        names = listing.splitlines() if suf == ".rar" else [l[7:] for l in listing.splitlines() if l.startswith("Path = ")]
        if not names or not all(_safe_member(n) for n in names):
            return "unsafe_or_empty_listing", 0
        dest.mkdir(parents=True, exist_ok=True)
        cmd = (["unrar", "x", "-o-", "-inul", "-p-", str(arc), str(dest) + "/"] if suf == ".rar"
               else ["7z", "x", "-y", "-snl-", "-bso0", "-bsp0", f"-o{dest}", str(arc)])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        files = [f for f in dest.rglob("*") if f.is_file() and not f.is_symlink()]
        if sum(f.stat().st_size for f in files) > MAX_ARCHIVE_BYTES:
            return "too_big", len(files)
        return ("extracted" if r.returncode == 0 else f"partial (exit {r.returncode})"), len(files)
    except Exception as e:  # noqa: BLE001
        return f"error ({type(e).__name__}: {e})"[:200], 0


def classify(ext: str, supported: set[str]) -> str:
    if ext in supported:
        return "screen"
    if ext in ARCHIVES:
        return "archive"
    if ext in CODE:
        return "code"
    return "skip"


def code_text(path: Path) -> str:
    try:
        raw = path.read_bytes()[:20_000_000]
    except OSError:
        return ""
    if path.suffix.lower() == ".ipynb":
        try:
            nb = json.loads(raw.decode("utf-8", "replace"))
            return "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        except Exception:  # noqa: BLE001
            return ""
    if path.suffix.lower() == ".spv":
        return ""                       # a zip of output XML: not code
    for enc in ("utf-8", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    return raw.decode("latin-1", "replace")


def main() -> None:
    project, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    from rngdetect.sources import registry
    supported = set(registry.SUPPORTED)
    try:
        indexed = set(json.loads((Path.home() / ".cache/rngdetect/index/meta.json").read_text())["seeds"])
    except Exception:  # noqa: BLE001
        indexed = set()

    rows, arch_map = [], {}
    files = [f for f in sorted(project.rglob("*")) if f.is_file() and not f.is_symlink()]
    for f in files:
        rel = f.relative_to(project)
        paper = rel.parts[0] if len(rel.parts) > 1 else ""
        if any(part.startswith("forensic_review") for part in rel.parts):
            continue
        ext = f.suffix.lower()
        if not paper:                   # files beside the paper folders: the set's own bookkeeping
            rows.append({"paper": "", "path": str(f), "ext": ext, "bytes": f.stat().st_size,
                         "class": "skip", "origin": "project bookkeeping"})
            continue
        rows.append({"paper": paper, "path": str(f), "ext": ext, "bytes": f.stat().st_size,
                     "class": classify(ext, supported), "origin": ""})
        if ext in ARCHIVES and paper:
            dest = work / "archives" / paper / re.sub(r"[^A-Za-z0-9_.-]+", "_", "__".join(rel.parts[1:]))
            status, n = extract_archive(f, dest)
            arch_map[str(dest)] = {"archive": str(f), "status": status, "members": n}
            rows[-1]["origin"] = status
            if dest.is_dir():
                for m in sorted(dest.rglob("*")):
                    if m.is_file() and not m.is_symlink():
                        e = m.suffix.lower()
                        rows.append({"paper": paper, "path": str(m), "ext": e, "bytes": m.stat().st_size,
                                     "class": classify(e, supported), "origin": str(f)})
    (work / "archives.json").write_text(json.dumps(arch_map, indent=1))
    with open(work / "inventory.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["paper", "path", "ext", "bytes", "class", "origin"])
        w.writeheader()
        w.writerows(rows)

    seeds = []
    for r in rows:
        if r["class"] != "code":
            continue
        for ln, line in enumerate(code_text(Path(r["path"])).splitlines(), 1):
            if len(line) > 2000:
                continue
            for lang, rx in SEED_RE:
                if r["ext"] not in LANG_EXTS[lang]:
                    continue
                m = rx.search(line)
                if not m:
                    continue
                g = m.group(1) if m.groups() else None
                seed = g if (g and re.fullmatch(r"[-+]?\d+", g)) else ""
                seeds.append({"paper": r["paper"], "file": r["path"], "line": ln, "language": lang,
                              "call": m.group(0)[:60], "seed": seed,
                              "indexed": ("" if seed == "" else ("yes" if int(seed) in indexed else "NO")),
                              "text": line.strip()[:200]})
                break
    with open(work / "seed_scan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["paper", "file", "line", "language", "call", "seed", "indexed", "text"])
        w.writeheader()
        w.writerows(seeds)

    by_paper = defaultdict(Counter)
    for r in rows:
        by_paper[r["paper"]][r["class"]] += 1
    papers = [p.name for p in sorted(project.iterdir()) if p.is_dir()]
    explicit = [s for s in seeds if s["seed"] != ""]
    summary = {
        "project": str(project), "n_paper_folders": len(papers), "n_files": len(rows),
        "by_class": dict(Counter(r["class"] for r in rows)),
        "by_ext": {c: dict(Counter(r["ext"] for r in rows if r["class"] == c).most_common()) for c in ("screen", "code", "archive", "skip")},
        "archives": {"n": len(arch_map), "by_status": dict(Counter(v["status"].split(" ")[0] for v in arch_map.values())),
                     "members": sum(v["members"] for v in arch_map.values())},
        "papers_with_screenable_files": sum(1 for p in papers if by_paper[p]["screen"]),
        "papers_with_no_files": sum(1 for p in papers if not sum(by_paper[p].values())),
        "seed_scan": {"lines": len(seeds), "files": len({s["file"] for s in seeds}),
                      "explicit_seeds": dict(Counter(s["seed"] for s in explicit).most_common()),
                      "seeds_not_indexed": sorted({int(s["seed"]) for s in explicit if s["indexed"] == "NO"})},
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
