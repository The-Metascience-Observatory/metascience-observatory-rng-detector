"""Backfill each reproduction repo with its paper's rngdetect replay kit.

Copies <paper>/forensic_review_rng/replay/ to <repo>/rngdetect_replay_kit/, runs it there, and
adds a "Generator details" section (before "## Files") plus Files/Run entries to the README.
Idempotent: a previous backfill is replaced.
Usage: scripts/backfill_repo_kits.py SCREEN_DIR [--paper PAPER_FOLDER] [--dry OUT_DIR]
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCREEN = Path(sys.argv[1])
DRY = "--dry" in sys.argv
KIT = "rngdetect_replay_kit"
START, END = "<!-- rngdetect-kit:start -->", "<!-- rngdetect-kit:end -->"


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=600)
    last = [l for l in (r.stdout or "").splitlines() if l.strip()]
    return r.returncode, (last[-1] if last else (r.stderr or "").strip()[-200:])


def code(spec, seed, mp, n):
    fam, dist = spec.split(":")[:2]
    m = re.fullmatch(r"(\S+) \+ (\S+) \* (\w+)", mp)
    a, b = m.group(1), m.group(2)
    if fam == "numpy_legacy" and dist == "uniform":
        py = f"`np.random.seed({seed})`, then `{a} + {b} * np.random.random_sample({n})`"
        mat = "rng('default')" if seed == 5489 else f"rng({seed})"
        ml = f"`{mat}`, then `{a} + {b} * rand({n}, 1)`"
        return py, ml
    if fam == "numpy_legacy" and dist == "normal":
        return f"`np.random.seed({seed})`, then `np.random.normal({a}, {b}, {n})`", "—"
    if fam == "r_mt" and dist == "uniform":
        hi = repr(round(float(a) + float(b), 12))
        return "— (R's generator)", f"R: `set.seed({seed})`, then `runif({n}, {a}, {hi})`"
    if fam == "r_mt" and dist == "normal":
        return "— (R's generator)", f"R: `set.seed({seed})`, then `rnorm({n}, {a}, {b})`"
    raise SystemExit(f"no wording for {spec}")


def section(kitdir, results):
    rows = []
    for line in (kitdir / "README.md").read_text().splitlines():
        m = re.match(r"\| (F\d+B\d+) \| (.*) \| `([^`]+)`, (\d+) \| (\d+)-(\d+) \| `([^`]+)` \| (\d+) claimed[^|]*\|$", line)
        if not m:
            continue
        blk, where, spec, seed, lo, hi, mp, claimed = m.groups()
        lo, hi = int(lo), int(hi)
        py, other = code(spec, int(seed), mp, hi + 1)
        rows.append(f"| {blk} | {where} | {py} | {other} | {lo}–{hi} | {results.get(blk, '?')} of {claimed} |")
    assert rows, kitdir
    normal = any("np.random.normal" in r for r in rows)
    lines = [
        START,
        "## Generator details",
        "",
        "Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.",
        f"`{KIT}/` replays each block in a fresh session and checks it cell by cell against the",
        "published values (`published_values.csv` gives each value's sheet and cell). The kit is",
        "written automatically from the screen's fits and covers only those blocks; the sections above",
        "cover the rest of the reproduction.",
        "",
        "| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes",
        "  the values that follow the first *k* draws; the code draws through the block's last position",
        "  and keeps the block's slice (see `replay.py`" + (" and `replay.R`" if (kitdir / "replay.R").exists() else "") + ").",
        "- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are",
        "  consistent with one run of the generator drawing them in order.",
    ]
    if normal:
        lines.append("- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).")
    if (kitdir / "replay.m").exists():
      lines += [
        "- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;",
        "  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the",
        "  MT19937 state file).",
      ]
    lines += [
        END,
        "",
    ]
    return "\n".join(lines)


def files_rows(kitdir):
    out = [f"| `{KIT}/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), "
           "`replay.py`" + (", `replay.m` (MATLAB/Octave)" if (kitdir / "replay.m").exists() else "")
           + (", `replay.R`" if (kitdir / "replay.R").exists() else "")
           + ", and the `compare.csv` they write |"]
    return out


def run_lines(kitdir):
    out = [f"    cd {KIT} && python replay.py" + (" && Rscript replay.R" if (kitdir / "replay.R").exists() else "")
           + (" && octave --no-gui --quiet replay.m" if (kitdir / "replay.m").exists() else "")]
    return out


def patch_readme(text, sec, kitdir):
    text = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n\n?", "", text, flags=re.S)
    text = "\n".join(l for l in text.splitlines() if f"`{KIT}/`" not in l and f"cd {KIT}" not in l) + "\n"
    assert text.count("\n## Files\n") == 1 and text.count("\n## Run\n") == 1
    text = text.replace("\n## Files\n", "\n" + sec + "\n## Files\n", 1)
    # Files table: add the kit row after the last table row of the Files section
    head, rest = text.split("\n## Files\n", 1)
    body, tail = rest.split("\n## Run\n", 1)
    bl = body.splitlines()
    last = max(i for i, l in enumerate(bl) if l.startswith("|"))
    bl[last + 1:last + 1] = files_rows(kitdir)
    # Run block: add after the last indented command line
    tl = tail.splitlines()
    ind = [i for i, l in enumerate(tl[:12]) if l.startswith("    ")]
    if ind:
        tl[ind[-1] + 1:ind[-1] + 1] = run_lines(kitdir)
    else:   # fenced block: insert before its closing fence
        fences = [i for i, l in enumerate(tl[:14]) if l.startswith("```")]
        tl[fences[1]:fences[1]] = [l.strip() for l in run_lines(kitdir)]
    return head + "\n## Files\n" + "\n".join(bl) + "\n\n## Run\n" + "\n".join(tl) + ("\n" if not tail.endswith("\n") or True else "")


PAPER = Path(sys.argv[sys.argv.index("--paper") + 1]).resolve() if "--paper" in sys.argv else None
gits = (sorted(PAPER.glob("*/.git")) if PAPER else      # paper folders, and grouped ones (likely_innocent/<doi>/)
        sorted({g.resolve() for g in [*SCREEN.glob("*/*/.git"), *SCREEN.glob("*/*/*/.git")]}))
if PAPER and not gits:
    raise SystemExit(f"no repo (a subfolder with .git) in {PAPER}")
for git in gits:
    repo, paper = git.parent, git.parent.parent
    src = paper / "forensic_review_rng" / "replay"
    dst = repo / KIT
    if DRY:
        tmp = Path(sys.argv[sys.argv.index("--dry") + 1]) / repo.name
        shutil.rmtree(tmp, ignore_errors=True)
        dst = tmp
    else:
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    results, summary = {}, []
    if (dst / "replay.py").exists():
        rc, last = run([sys.executable, "-I", "replay.py"], dst)
        out = subprocess.run([sys.executable, "-I", "replay.py"], cwd=dst, capture_output=True, text=True).stdout
        for m in re.finditer(r"^(F\d+B\d+): (\d+) of \d+ claimed", out, re.M):
            results[m.group(1)] = int(m.group(2))
        summary.append(("python", rc, last))
    if (dst / "replay.R").exists():
        out = subprocess.run(["Rscript", "replay.R"], cwd=dst, capture_output=True, text=True)
        for m in re.finditer(r"^(F\d+B\d+): (\d+) of \d+ claimed", out.stdout, re.M):
            results[m.group(1)] = int(m.group(2))
        summary.append(("R", out.returncode, out.stdout.strip().splitlines()[-1]))
    if (dst / "replay.m").exists():
        rc, last = run(["octave", "--no-gui", "--quiet", "replay.m"], dst)
        summary.append(("octave", rc, last))
    sec = section(dst, results)
    readme = repo / "README.md"
    new = patch_readme(readme.read_text(), sec, dst)
    if DRY:
        (dst.parent / f"{repo.name}.README.md").write_text(new)
    else:
        readme.write_text(new)
    print(repo.name, summary)
