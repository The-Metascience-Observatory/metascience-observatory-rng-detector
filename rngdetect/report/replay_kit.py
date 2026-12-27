"""Standalone replay kit for one paper's rng findings: runnable code that regenerates every
matched value, checked when it is written.

`write_kit(paper_dir, results, doc)` writes `<paper>/forensic_review_rng/replay/`:

- `published_values.csv`: every matched value: block, index in the block, where it is printed
  (table cell or spreadsheet cell, and the cell text for tables), the value as the screen read it,
  and whether the block's fit claims it (clipped points are listed but not claimed).
- `replay.py`: plain NumPy / Python `random`, no `rngdetect` import. One readable section per
  matched block: seed the generator, take the stream positions, apply the fitted map with the
  rounder parameters that still reproduce every claimed value. It writes `compare.csv`
  (published, generated, diff) and exits non-zero if a claimed value is not reproduced within
  half its printed rounding step.
- `replay.R` for R streams (`set.seed`), `replay.m` (+ `mt19937_seed<S>_state.txt`) for NumPy legacy
  uniform streams that MATLAB's `rng(seed); rand` emits identically (Octave loads the state file).
- `README.md`: what the kit is and the result of its own check.

Then the kit checks itself: the standalone code's values must equal the detector's own generated
values (catches a wrong translation of the stream), and `replay.py` / `replay.R` / Octave are run.
The outcome goes into each finding as `computed.replay_kit`, and every listed block gains the fit
(`a`, `b`), the parameters used and the rounding tolerance.

Each block reseeds its generator: the kit reproduces each matched block on its own. The authors'
program probably drew consecutive blocks from one stream (the stream positions say so); writing
that up is the human (or agent) step that follows.
"""

from __future__ import annotations

import csv
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..generators import SPEC_BY_NAME, generate
from ..generators.matlab import DEFAULT_SEED_EQUIVALENT
from .important import add_important

KIT_DIR = "replay"
MAX_DECIMALS = 12
PY_TIMEOUT = 300

MATLAB_GENS = {"matlab", "matlab_v5", "matlab_v4"}
# MATLAB blocks are replayed in Python from the exact draws MATLAB exported (randn's ziggurat has no
# bit-exact open reimplementation): the kit ships the block's window as a text file.
PY_FAMILIES = {"numpy_legacy", "numpy_pcg64", "numpy_mt19937", "python_random"} | MATLAB_GENS


def _matlab_call(spec, seed: int, length: int) -> str:
    g, fam = spec.generator, spec.family
    fn = "rand" if fam == "uniform" else "randn"
    if g == "matlab":
        return f"rng({seed}); {fn}({length}, 1)"
    return f"{fn}('{'state' if g == 'matlab_v5' else 'seed'}', {seed}); {fn}({length}, 1)"


def _matlab_file(p: dict) -> str:
    start, end = max(p["offset"], 0), p["offset"] + p["n"]
    return f"matlab_{p['spec'].name.replace(':', '_')}_seed{p['seed']}_{start}-{end - 1}.txt"


# ------------------------------------------------------------------------------ helpers

def _decimals(x: float) -> int:
    s = f"{float(x):.12g}"     # 12 significant digits drop spreadsheet float noise (8.959999999999997)
    if "e" in s or "E" in s:
        m, e = s.lower().split("e")
        d = len(m.split(".")[1].rstrip("0")) if "." in m else 0
        return min(MAX_DECIMALS, max(0, d - int(e)))
    return min(MAX_DECIMALS, len(s.split(".")[1].rstrip("0"))) if "." in s else 0


def _tolerances(obs: np.ndarray) -> np.ndarray:
    """Half the printed rounding step of each value, from the decimals it shows (tables printed
    to significant figures mix 0.74406 and 4.0968 in one column); a relative floor covers
    full-precision (spreadsheet) values."""
    half = np.array([0.5 * 10.0 ** (-_decimals(v)) for v in obs], dtype=float)
    return np.maximum(half * (1 + 1e-9), 1e-10 * np.maximum(1.0, np.abs(obs)))


def _clean(s) -> str:
    """One line of plain text for a code comment or a table cell."""
    return " ".join(str(s or "").split()).replace("|", "/")[:110]


def _lit(x: float) -> str:
    """Shortest literal that round-trips."""
    if float(x).is_integer() and abs(x) < 1e15:
        return str(int(x))
    return repr(float(x))


def _minimax(draws: np.ndarray, obs: np.ndarray, tol: np.ndarray, claimed: np.ndarray):
    """(a, b, s): the map minimising the largest |a + b*draw - obs| / tol over the claimed values
    (a small linear program). s <= 1 means every claimed value can be reproduced to its printed
    precision; s > 1 says by how many rounding steps the best possible map still misses."""
    from scipy.optimize import linprog
    k = claimed & np.isfinite(draws)
    d, o, t = draws[k], obs[k], tol[k]
    if len(d) < 2:
        return None
    # x = (a, b, s): minimise s subject to +-(a + b d - o) <= s t
    A = np.vstack([np.c_[np.ones_like(d), d, -t], np.c_[-np.ones_like(d), -d, -t]])
    rhs = np.r_[o, -o]
    r = linprog([0, 0, 1], A_ub=A, b_ub=rhs, bounds=[(None, None), (None, None), (0, None)], method="highs")
    return (float(r.x[0]), float(r.x[1]), float(r.x[2])) if r.status == 0 else None


def _snap(a: float, b: float, draws: np.ndarray, obs: np.ndarray, tol: np.ndarray, claimed: np.ndarray):
    """(a, b, decimals, excess): the fewest-decimals map that reproduces every claimed value,
    tried around the screen's fit and around the minimax map; else the minimax map itself (which
    reproduces them when any map can), with `excess` = its worst miss in rounding steps."""
    def ok(ra, rb):
        g = ra + rb * draws
        return bool(np.all(np.abs(g - obs)[claimed] <= tol[claimed]))
    mm = _minimax(draws, obs, tol, claimed)
    centres = [(a, b)] + ([(mm[0], mm[1])] if mm else [])
    for d in range(0, 13):
        for ca, cb in centres:
            ra, rb = round(ca, d), round(cb, d)
            if rb != 0 and ok(ra, rb):
                return ra, rb, d, None
    if mm and ok(mm[0], mm[1]):
        return mm[0], mm[1], None, None
    if mm:
        return mm[0], mm[1], None, mm[2]
    return a, b, None, None


def _location_tables(hit: dict, file: Path) -> list[dict]:
    """Per value of a table hit: grid row/col (1-based, header rows included) and the cell text."""
    from .table_review import hit_cells
    from .workbench import _table_context
    det = _table_context(file)["detector"].get((hit.get("context") or {}).get("table_id"))
    label = (det or {}).get("label") or (hit.get("context") or {}).get("table_label") or hit.get("locator")
    cells = hit_cells(hit, det["cells"], det["header_rows"]) if det else [None] * len(hit["observed"])
    out = []
    for rc in cells:
        if rc is None:
            out.append({"location": f"{label}", "cell_text": ""})
        else:
            r, c = rc
            text = det["cells"][r][c] if r < len(det["cells"]) and c < len(det["cells"][r]) else ""
            out.append({"location": f"{label}, row {r + 1}, column {c + 1}", "cell_text": text})
    return out


def _location_sheet(hit: dict, file: Path) -> list[dict]:
    from .workbench import _a1, _sheet_block_cells, _sheet_name
    cells, _ = _sheet_block_cells(hit, file)
    sheet = _sheet_name(hit)
    pre = f"{file.name}" + (f" [{sheet}]" if sheet else "")
    if not cells:
        return [{"location": pre, "cell_text": ""} for _ in hit["observed"]]
    from ..sources.column_pairs import is_pair, parse
    label = (hit.get("extra") or {}).get("cells") or (hit.get("context") or {}).get("cells")
    if is_pair(label):
        _, op, base = parse(label)
        sign = "-" if op == "minus" else "/"
        return [{"location": f"{pre} {_a1(r, c)} {sign} {_a1(r, base)}", "cell_text": ""} for r, c in cells]
    return [{"location": f"{pre} {_a1(r, c)}", "cell_text": ""} for r, c in cells]


def _locations(hit: dict) -> list[dict]:
    file = Path(hit["file"])
    try:
        locs = (_location_tables(hit, file) if hit.get("source_kind") == "jats_table"
                else _location_sheet(hit, file) if hit.get("source_kind") == "tabular" else [])
    except Exception:  # noqa: BLE001  (a location is a convenience; the replay does not need it)
        locs = []
    n = len(hit["observed"])
    if len(locs) != n:
        locs = (locs + [{"location": hit.get("locator") or "", "cell_text": ""}] * n)[:n]
    return locs


# -------------------------------------------------------------------- code per generator

def _py_stream(spec, seed: int, length: int) -> list[str]:
    """Python lines that leave `stream` = the first `length` draws of the spec's stream."""
    g, fam = spec.generator, spec.variant or spec.family
    if g == "numpy_legacy":
        lines = [f"rs = np.random.RandomState({seed})"]
        lines += ["rs.randint(0, 2**16)   # one 32-bit word consumed before the block (randint, shuffle, choice)"] * spec.word_shift
        if fam == "uniform":
            lines.append(f"stream = rs.random_sample({length})   # np.random.uniform / random_sample"
                         + (f"; MATLAB rng({chr(39) + 'default' + chr(39) if seed == DEFAULT_SEED_EQUIVALENT else seed}); rand"
                            if not spec.word_shift and seed != 0 else ""))
        else:
            if spec.alignment == "odd":
                lines.append("rs.random_sample(1)   # an odd number of uniform draws before the normals")
            lines.append(f"stream = rs.standard_normal({length})   # np.random.normal(loc, scale) = loc + scale * this")
        return lines
    if g in ("numpy_pcg64", "numpy_mt19937"):
        mk = (f"np.random.default_rng({seed})" if g == "numpy_pcg64"
              else f"np.random.Generator(np.random.MT19937({seed}))")
        call = "random" if fam == "uniform" else "standard_normal"
        return [f"rng = {mk}", f"stream = rng.{call}({length})"]
    if g == "python_random":
        lines = [f"r = random.Random({seed})   # random.seed({seed})"]
        lines += ["r.getrandbits(32)   # one 32-bit word consumed before the block (shuffle, choice, randrange)"] * spec.word_shift
        if fam == "uniform":
            lines.append(f"stream = np.array([r.random() for _ in range({length})])")
        elif fam == "normalvariate":
            lines.append(f"stream = np.array([r.normalvariate(0.0, 1.0) for _ in range({length})])")
        else:
            if spec.alignment == "odd":
                lines.append("r.random()   # an odd number of uniform draws before the normals")
            lines.append(f"stream = np.array([r.gauss(0.0, 1.0) for _ in range({length})])")
        return lines
    raise KeyError(g)


def _r_stream(spec, seed: int, length: int) -> list[str]:
    lines = [f"set.seed({seed})"]
    if spec.family == "uniform":
        lines.append(f"stream <- runif({length})")
    else:
        if spec.alignment == "odd":
            lines.append("invisible(runif(1))   # an odd number of uniform draws before the normals")
        lines.append(f"stream <- rnorm({length})   # rnorm(n, mean, sd) = mean + sd * this")
    return lines


def _matlab_ok(spec, seed: int) -> bool:
    return (spec.generator == "numpy_legacy" and spec.family == "uniform" and not spec.word_shift and seed != 0)


# ----------------------------------------------------------------------------- the kit

def _blocks_by_row(results: list[dict]) -> list[list[dict]]:
    """The listed blocks of every finding, in the order `build_document` writes the rows."""
    from .workbench import MAX_BLOCKS_LISTED, _blocks, _group_key
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        for h in r.get("hits") or []:
            if h["tier"] <= 2 and h.get("role_hint") != "jitter":
                groups[_group_key(h)].append(h)
    return [_blocks(hs)[:MAX_BLOCKS_LISTED] for _, hs in sorted(groups.items(), key=lambda kv: str(kv[0]))]


def _plan_block(hit: dict, bid: str) -> dict:
    spec = SPEC_BY_NAME[hit["generator"]]
    # `offset` is the stream position of observed[0] (`extra.stream_offset_of_obs0` is that of
    # the whole sequence's first value, i.e. offset - obs_start).
    seed, off, n = int(hit["seed"]), int(hit["offset"]), int(hit["n"])
    obs = np.asarray(hit["observed"], dtype=float)
    a, b = float(hit["a"]), float(hit["b"])
    clipped = set((hit.get("extra") or {}).get("clipped_indices") or [])
    claimed = np.array([i not in clipped for i in range(len(obs))])
    tol = _tolerances(obs)
    det = np.asarray(hit.get("generated") or [], dtype=float)
    note = np.array(["set aside by the screen's fit" if not c else "" for c in claimed], dtype=object)
    if claimed.sum() > n and len(det) == len(obs):     # the fit left out points it did not list
        resid = np.where(claimed, np.abs(obs - det), -1.0)
        for i in np.argsort(-resid)[: int(claimed.sum()) - n]:
            claimed[i] = False
            note[i] = "left out by the screen's fit"
    kind = hit.get("kind")
    plan = {"id": bid, "hit": hit, "spec": spec, "seed": seed, "offset": off, "n": n, "obs": obs,
            "claimed": claimed, "tol": tol, "a_fit": a, "b_fit": b, "kind": kind, "note": note,
            "rule": "round", "clipped_at_bound": 0,
            # the screen's own acceptance (match.affine.tolerance): 1.5 x precision or 1e-4 x range
            "fit_tol": max(1.5 * float(tol.max()), 1e-4 * (float(np.ptp(obs[claimed])) if claimed.any() else 0.0)),
            "lang": ("python" if spec.generator in PY_FAMILIES else "r" if spec.generator == "r_mt" else None)}
    m = len(obs)
    plan["n"] = n = m                         # the window the block covers, claimed or not
    if kind not in ("ordered", None) or len(det) != m:
        plan["lang"] = None                   # trend / paired / sorted matches: no plain affine replay
        plan["why_not"] = f"{kind} match: the kit replays only ordered affine blocks"
        return plan
    if plan["lang"] is None:
        plan["why_not"] = f"{spec.generator} streams need {spec.generator.split('_')[0]} itself"
        return plan
    lead = max(0, -off)                      # values printed before the block's first draw
    if lead:
        claimed[:lead] = False
        note[:lead] = "printed before the block's first draw"
    plan["lead"] = lead
    stream = generate(spec, seed, off + n) if off + n > 0 else np.empty(0)
    draws = np.concatenate([np.full(lead, np.nan), stream[max(off, 0):off + n]])
    # the printed value is round(), floor() or ceil() of the generated one at the printed precision
    # (floor puts the generated value in [v, v + step), within half a step of v + step/2). floor(a + b u)
    # = round(a - step/2 + b u), so the rules fit equally well; keep the one with the roundest map
    # (integer scores drawn as floor(1 + 5 u) read better than round(0.5 + 5 u)), round on a tie.
    shifts = {"round": 0.0, "floor": 1.0, "ceil": -1.0}

    def choose(cl):
        coarse = bool(cl.any()) and float(tol[cl].min()) >= 5e-7
        fits = [(rule, _snap(a, b, draws, obs + sh * tol, tol, cl))
                for rule, sh in shifts.items() if rule == "round" or coarse]
        feasible = [f for f in fits if f[1][3] is None]     # no exact map: say round, not a rule it fits no better
        return (min(feasible, key=lambda f: 99 if f[1][2] is None else f[1][2]) if feasible else fits[0])

    rule, fit = choose(claimed)
    # values held at the column's bound (a negative draw printed as 0, a Likert 0.4 printed as 1):
    # only when no map reproduces the block, set aside the values printed at the column's minimum
    # (maximum) that the screen's fit or the best map puts below (above) it, refit, and claim back
    # any of them the new map reproduces.
    if fit[3] is not None and claimed.sum() >= 3:
        lo, hi = obs[claimed].min(), obs[claimed].max()
        cand = np.zeros(len(obs), bool)
        for g in ([det] if len(det) == len(obs) else []) + [fit[0] + fit[1] * draws]:
            with np.errstate(invalid="ignore"):
                cand |= claimed & (((obs == lo) & (g < lo - tol)) | ((obs == hi) & (g > hi + tol)))
        if 0 < cand.sum() <= claimed.sum() - 3:
            rule2, fit2 = choose(claimed & ~cand)
            g2 = fit2[0] + fit2[1] * draws
            with np.errstate(invalid="ignore"):
                cand &= ~(np.abs(obs + shifts[rule2] * tol - g2) <= tol)
            if cand.any():
                claimed &= ~cand
                note[cand] = "held at the column's bound (clipped)"
                rule, fit = choose(claimed)
                plan["clipped_at_bound"] = int(cand.sum())
    ra, rb, d, excess = fit
    plan.update(draws=draws, a=ra, b=rb, decimals_of_params=d, generated=ra + rb * draws, excess=excess,
                rule=rule, shift=shifts[rule])
    return plan


def _family_word(spec) -> str:
    return "u" if spec.family == "uniform" else "z"


def _describe(hit: dict) -> str:
    ctx = hit.get("context") or {}
    where = ctx.get("table_label") or hit.get("locator") or ""
    if ctx.get("sheet"):
        where = f"{ctx.get('file') or Path(hit['file']).name} [{ctx['sheet']}]"
    return _clean(f"{where}, {hit.get('axis')} '{_clean(hit.get('family'))[:60]}'")


def _py_source(plans: list[dict]) -> str:
    out = ['"""Regenerate the values the rngdetect screen matched in this paper (generated by',
           'rngdetect.report.replay_kit; no rngdetect needed to run it).',
           "",
           "Each block below seeds its generator, takes the matched stream positions and applies the",
           "affine map value = a + b * draw. `published_values.csv` holds the published values; this",
           "script writes `compare.csv` (published, generated, diff = published - generated) and exits",
           "non-zero unless every claimed value is reproduced within half its printed rounding step.",
           '"""', "", "import csv", "import random   # noqa: F401  (python_random blocks)", "import sys",
           "from pathlib import Path", "", "import numpy as np", "",
           "HERE = Path(__file__).resolve().parent", "GEN = {}", ""]
    for p in plans:
        h, spec = p["hit"], p["spec"]
        head = (f"# --- {p['id']}. {_describe(h)}: {p['n']} values; {spec.name}, seed {p['seed']}, "
                f"stream positions {p['offset']}-{p['offset'] + p['n'] - 1}")
        out.append(head)
        if p["lang"] != "python":
            out.append(f"# not replayed here: {p.get('why_not') or 'R stream, see replay.R'}")
            out.append("")
            continue
        if spec.generator in MATLAB_GENS:
            start, end = max(p["offset"], 0), p["offset"] + p["n"]
            out += [f"# MATLAB: {_matlab_call(spec, p['seed'], end)}  -- positions {start}-{end - 1} of that output,",
                    f"# exported from MATLAB itself into {_matlab_file(p)} (one draw per line, full precision)",
                    f"stream = np.full({end}, np.nan)",
                    f"stream[{start}:{end}] = np.loadtxt(HERE / {_matlab_file(p)!r}, ndmin=1)"]
        else:
            out += _py_stream(spec, p["seed"], p["offset"] + p["n"])
        w = _family_word(spec)
        if p.get("lead"):
            out.append(f"{w} = np.concatenate([np.full({p['lead']}, np.nan), stream[0:{p['offset'] + p['n']}]])"
                       f"   # the first {p['lead']} printed value(s) come before the block")
        else:
            out.append(f"{w} = stream[{p['offset']}:{p['offset'] + p['n']}]")
        rng_note = (f"   # uniform on [{_lit(min(p['a'], p['a'] + p['b']))}, {_lit(max(p['a'], p['a'] + p['b']))})"
                    if spec.family == "uniform" else f"   # normal, mean {_lit(p['a'])}, sd {_lit(abs(p['b']))}")
        out.append(f"GEN[{p['id']!r}] = {_lit(p['a'])} + {_lit(p['b'])} * {w}{rng_note}")
        out.append("")
    out += [
        "# --- compare with the published values ----------------------------------------------",
        "rows = list(csv.DictReader(open(HERE / 'published_values.csv', encoding='utf-8')))",
        "out, tally = [], {}",
        "for r in rows:",
        "    b, i = r['block'], int(r['index'])",
        "    pub, tol, claimed = float(r['published']), float(r['tolerance']), r['claimed'] == '1'",
        "    # printed = round(), floor() or ceil() of the generated value at the printed precision",
        "    centre = pub + {'round': 0.0, 'floor': tol, 'ceil': -tol}[r['rule']]",
        "    g = GEN.get(b)",
        "    if g is None:",
        "        tally.setdefault(b, [0, 0, 0, 0, 0])[1] += claimed   # not a Python block (see replay.R)",
        "        continue",
        "    gen = None if g[i] != g[i] else float(g[i])",
        "    miss = None if gen is None else abs(centre - gen)",
        "    ok = gen is not None and miss <= tol",
        "    near = gen is not None and not ok and miss <= 3 * tol   # one unit of the last digit",
        "    fit = gen is not None and not ok and not near and miss <= float(r['fit_tolerance'])   # the screen's own tolerance",
        "    k = tally.setdefault(b, [0, 0, 0, 0, 0])",
        "    k[0] += ok and claimed",
        "    k[1] += claimed",
        "    k[2] += gen is not None",
        "    k[3] += near and claimed",
        "    k[4] += fit and claimed",
        "    d = None if gen is None else pub - gen",
        "    out.append({'block': b, 'index': i, 'location': r['location'], 'published': r['published'], 'rule': r['rule'],",
        "                'generated': '' if gen is None else repr(gen),",
        "                'diff': '' if d is None else ('0' if d == 0 else f'{d:.2e}'), 'claimed': r['claimed']})",
        "if GEN:   # with no Python blocks (R only), replay.R writes compare.csv",
        "    with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:",
        "        w = csv.DictWriter(f, list(out[0]))",
        "        w.writeheader()",
        "        w.writerows(out)",
        "ok = n = skipped = near = fit = 0",
        "for b, (k_ok, k_n, k_gen, k_near, k_fit) in tally.items():",
        "    if k_gen == 0:",
        "        print(f'{b}: not replayed in Python')",
        "        skipped += 1",
        "        continue",
        "    print(f'{b}: {k_ok} of {k_n} claimed values reproduced' + (f'; {k_near} more within one unit of the last printed digit' if k_near else '')",
        "          + (f'; {k_fit} more within the screen\\'s fit tolerance' if k_fit else ''))",
        "    ok += k_ok",
        "    n += k_n",
        "    near += k_near",
        "    fit += k_fit",
        "print(f'\\n{ok} of {n} claimed values reproduced' + (f' ({near} more within one unit of the last printed digit)' if near else '')",
        "      + (f' ({fit} more within the screen\\'s fit tolerance)' if fit else '')",
        "      + (f' ({skipped} block(s) not replayed in Python)' if skipped else '') + '.')",
        "if n == 0:",
        "    print('No block of this paper is replayed in Python; see replay.R / README.md.')",
        "sys.exit(0 if ok == n else 1)",
        ""]
    return "\n".join(out)


def _r_source(plans: list[dict]) -> str | None:
    rp = [p for p in plans if p["lang"] == "r"]
    if not rp:
        return None
    # replay.py writes compare.csv when it has blocks of its own; otherwise R writes it
    cmp_name = "compare_R.csv" if any(p["lang"] == "python" for p in plans) else "compare.csv"
    out = ["# Regenerate the R-stream blocks the rngdetect screen matched in this paper.",
           "# Generated by rngdetect.report.replay_kit. Base R only; exits non-zero on any mismatch.",
           "", 'pub <- read.csv("published_values.csv", encoding = "UTF-8", stringsAsFactors = FALSE)',
           "gen <- list()", ""]
    for p in rp:
        spec = p["spec"]
        out.append(f"# --- {p['id']}. {_describe(p['hit'])}: {p['n']} values; seed {p['seed']}, "
                   f"stream positions {p['offset']}-{p['offset'] + p['n'] - 1}")
        out += _r_stream(spec, p["seed"], p["offset"] + p["n"])
        w = _family_word(spec)
        if p.get("lead"):
            out.append(f"{w} <- c(rep(NA, {p['lead']}), stream[1:{p['offset'] + p['n']}])")
        else:
            out.append(f"{w} <- stream[{p['offset'] + 1}:{p['offset'] + p['n']}]")
        out.append(f'gen[["{p["id"]}"]] <- {_lit(p["a"])} + {_lit(p["b"])} * {w}')
        out.append("")
    out += ["ok <- 0; n <- 0; near <- 0; fitn <- 0; cmp <- list()",
            "for (b in names(gen)) {",
            "  rows <- pub[pub$block == b, ]",
            "  g <- gen[[b]][rows$index + 1]",
            "  shift <- ifelse(rows$rule == 'floor', 1, ifelse(rows$rule == 'ceil', -1, 0)) * rows$tolerance",
            "  dd <- rows$published - g",
            "  cmp[[b]] <- data.frame(block = b, index = rows$index, location = rows$location,",
            "                         published = rows$published, rule = rows$rule,",
            "                         generated = ifelse(is.na(g), '', formatC(g, digits = 17, format = 'g')),",
            "                         diff = ifelse(is.na(dd), '', ifelse(dd == 0, '0', sprintf('%.2e', dd))),",
            "                         claimed = rows$claimed, stringsAsFactors = FALSE)",
            "  d <- abs(dd + shift)   # printed = round(), floor() or ceil() of the generated value",
            "  cl <- rows$claimed == 1",
            "  hit <- !is.na(g) & d <= rows$tolerance & cl",
            "  nr <- !is.na(g) & !hit & d <= 3 * rows$tolerance & cl   # one unit of the last digit",
            "  ft <- !is.na(g) & !hit & !nr & d <= rows$fit_tolerance & cl   # the screen's own tolerance",
            "  cat(sprintf('%s: %d of %d claimed values reproduced%s%s\\n', b, sum(hit), sum(cl),",
            "              if (sum(nr) > 0) sprintf('; %d more within one unit of the last printed digit', sum(nr)) else '',",
            "              if (sum(ft) > 0) sprintf(\"; %d more within the screen's fit tolerance\", sum(ft)) else ''))",
            "  ok <- ok + sum(hit); n <- n + sum(cl); near <- near + sum(nr); fitn <- fitn + sum(ft)",
            "}",
            f"write.csv(do.call(rbind, cmp), \"{cmp_name}\", row.names = FALSE, fileEncoding = \"UTF-8\")",
            "cat(sprintf('\\n%d of %d claimed values reproduced in R%s%s.\\n', ok, n,",
            "            if (near > 0) sprintf(' (%d more within one unit of the last printed digit)', near) else '',",
            "            if (fitn > 0) sprintf(\" (%d more within the screen's fit tolerance)\", fitn) else ''))",
            "quit(status = if (ok == n && n > 0) 0 else 1)", ""]
    return "\n".join(out)


def _m_source(plans: list[dict], kit: Path) -> str | None:
    mp = [p for p in plans if p["lang"] == "python" and _matlab_ok(p["spec"], p["seed"])]
    if not mp:
        return None
    out = ["% Regenerate the MATLAB-equivalent blocks the rngdetect screen matched in this paper.",
           "% Generated by rngdetect.report.replay_kit. Runs in MATLAB and GNU Octave: MATLAB's",
           "% rng(seed) / rng('default') stream is NumPy's RandomState(seed); Octave loads that state.",
           "", "ok = 0; n = 0;", ""]
    for p in mp:
        seed = p["seed"]
        state = kit / f"mt19937_seed{seed}_state.txt"
        if not state.exists():
            s = np.random.RandomState(seed).get_state()
            state.write_text("\n".join(str(int(k)) for k in s[1]) + "\n1\n")
        mat = "rng('default');" if seed == DEFAULT_SEED_EQUIVALENT else f"rng({seed});"
        pub = ", ".join(_lit(v) for v in p["obs"])
        tol = ", ".join(repr(float(t)) for t in p["tol"])
        cl = ", ".join("1" if c else "0" for c in p["claimed"])
        out += [f"% --- {p['id']}. {_describe(p['hit'])}: {p['n']} values; stream positions "
                f"{p['offset']}-{p['offset'] + p['n'] - 1}",
                "if exist('OCTAVE_VERSION', 'builtin')",
                f"  rand('state', load('{state.name}'));",
                "else",
                f"  {mat}",
                "end",
                f"stream = rand({p['offset'] + p['n']}, 1);",
                (f"u = [nan({p['lead']}, 1); stream(1:{p['offset'] + p['n']})];" if p.get("lead")
                 else f"u = stream({p['offset'] + 1}:{p['offset'] + p['n']});"),
                f"g = {_lit(p['a'])} + {_lit(p['b'])} * u;",
                f"pub = [{pub}]';", f"tol = [{tol}]';", f"cl = [{cl}]' == 1;",
                (f"k = abs(pub + {_lit(p['shift'])} * tol - g) <= tol & cl;   % printed = {p['rule']}() of the generated value"
                 if p.get("shift") else "k = abs(pub - g) <= tol & cl;"),
                f"fprintf('{p['id']}: %d of %d claimed values reproduced\\n', nnz(k), nnz(cl));",
                "ok = ok + nnz(k); n = n + nnz(cl);", ""]
    out.append("fprintf('\\n%d of %d claimed values reproduced in MATLAB/Octave.\\n', ok, n);")
    return "\n".join(out) + "\n"


def _run(cmd: list[str], cwd: Path) -> dict:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=PY_TIMEOUT,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ran": False, "error": f"{type(e).__name__}: {e}"[:300]}
    last = (r.stdout.strip().splitlines() or [""])[-1]
    m = re.match(r"(\d+) of (\d+) claimed", last)
    res = {"ran": True, "exit": r.returncode, "summary": last[:300]}
    if m:
        res["reproduced"], res["claimed"] = int(m.group(1)), int(m.group(2))
    if r.returncode and r.stderr:
        res["stderr"] = r.stderr.strip()[-300:]
    return res


class _ReadCache:
    """Read each workbook once while a kit is written: locating cells otherwise re-reads the
    whole file for every block. The module functions are restored on exit."""

    def __enter__(self):
        from . import workbench
        from ..sources import tabular
        self.mods = [(tabular, "_read"), (workbench, "_raw_sheet")]
        self.saved = [getattr(m, n) for m, n in self.mods]
        for (m, n), f in zip(self.mods, self.saved):
            cache: dict = {}

            def cached(*args, _f=f, _c=cache, **kw):
                key = (tuple(str(a) for a in args), tuple(sorted((k, str(v)) for k, v in kw.items())))
                if key not in _c:
                    _c[key] = _f(*args, **kw)
                return _c[key]
            setattr(m, n, cached)
        return self

    def __exit__(self, *exc):
        for (m, n), f in zip(self.mods, self.saved):
            setattr(m, n, f)
        return False


def write_kit(paper_dir: Path, results: list[dict], doc: dict, *, check: bool = True,
              run_dir_name: str = "forensic_review_rng") -> dict:
    """Write `<paper>/<run_dir_name>/replay/`, check it, and annotate `doc` in place.
    Returns a summary {n_blocks, python, r, octave, translation_ok, ...}."""
    with _ReadCache():
        return _write_kit(paper_dir, results, doc, check=check, run_dir_name=run_dir_name)


def _write_kit(paper_dir: Path, results: list[dict], doc: dict, *, check: bool,
               run_dir_name: str) -> dict:
    rows = doc.get("findings") or []
    blocks_by_row = _blocks_by_row(results)
    kit = Path(paper_dir) / run_dir_name / KIT_DIR
    summary = {"dir": f"{run_dir_name}/{KIT_DIR}", "n_blocks": 0, "rows_matched": len(rows) == len(blocks_by_row)}
    if not rows:
        return summary
    if not summary["rows_matched"]:
        summary["error"] = f"{len(rows)} findings but {len(blocks_by_row)} hit groups; kit not written"
        return summary
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir(parents=True)
    plans, csv_rows = [], []
    for fi, blocks in enumerate(blocks_by_row, 1):
        for bi, h in enumerate(blocks, 1):
            p = _plan_block(h, f"F{fi}B{bi}")
            p["row"] = fi - 1
            plans.append(p)
            for i, (v, loc) in enumerate(zip(p["obs"], _locations(h))):
                csv_rows.append({"block": p["id"], "finding": rows[fi - 1].get("id") or rows[fi - 1].get("slug"),
                                 "index": i, "location": loc["location"], "cell_text": loc["cell_text"],
                                 "published": repr(float(v)), "tolerance": repr(float(p["tol"][i])),
                                 "rule": p["rule"], "fit_tolerance": repr(float(p["fit_tol"])),
                                 "claimed": "1" if p["claimed"][i] else "0", "note": p["note"][i]})
    with open(kit / "published_values.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    for p in plans:
        if p["lang"] == "python" and p["spec"].generator in MATLAB_GENS:
            win = p["draws"][p.get("lead", 0):]
            (kit / _matlab_file(p)).write_text("".join(f"{float(v)!r}\n" for v in win))
    (kit / "replay.py").write_text(_py_source(plans))
    r_src, m_src = _r_source(plans), _m_source(plans, kit)
    if r_src:
        (kit / "replay.R").write_text(r_src)
    if m_src:
        (kit / "replay.m").write_text(m_src)

    summary["translation_ok"] = None
    summary["n_blocks"] = len(plans)
    summary["n_blocks_python"] = sum(p["lang"] == "python" for p in plans)
    summary["n_blocks_r"] = sum(p["lang"] == "r" for p in plans)
    summary["n_blocks_not_replayable"] = sum(p["lang"] is None for p in plans)
    if check:
        # this interpreter, not whichever `python3` is first on PATH (which may lack numpy)
        summary["python"] = _run([sys.executable, "-I", "replay.py"], kit) if summary["n_blocks_python"] else None
        summary["r"] = (_run(["Rscript", "replay.R"], kit) if r_src and shutil.which("Rscript") else
                        ({"ran": False, "error": "Rscript not found"} if r_src else None))
        summary["octave"] = (_run(["octave", "--no-gui", "--quiet", "replay.m"], kit) if m_src and shutil.which("octave")
                             else ({"ran": False, "error": "octave not found"} if m_src else None))
    # translation check: what the emitted replay.py computed (compare.csv) must equal the values
    # this module computed from the detector's own stream definitions, block by block.
    if check and summary.get("python", {}) and (kit / "compare.csv").exists():
        mine = {p["id"]: p["generated"] for p in plans if p["lang"] == "python" and "generated" in p}
        bad = 0
        with open(kit / "compare.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                g = mine.get(r["block"])
                if g is None or not r["generated"]:
                    continue
                want = float(g[int(r["index"])])
                bad += not (math.isfinite(want) and abs(float(r["generated"]) - want) <= 1e-12 * max(1.0, abs(want)))
        summary["translation_ok"] = bad == 0
    m = re.search(r"\((\d+) more within one unit", (summary.get("python") or {}).get("summary") or "")
    summary["n_last_digit"] = int(m.group(1)) if m else 0
    m = re.search(r"\((\d+) more within the screen's fit", (summary.get("python") or {}).get("summary") or "")
    summary["n_within_fit"] = int(m.group(1)) if m else 0
    checks = [c for c in (summary.get("python"), summary.get("r"), summary.get("octave")) if c]
    # replay.m always exits 0, so the counts it prints are compared too
    summary["all_reproduced"] = (bool(checks) and all(c.get("exit") == 0 and c.get("reproduced") == c.get("claimed")
                                                      for c in checks)
                                 and summary["translation_ok"] is not False and summary["n_blocks_not_replayable"] == 0)
    (kit / "README.md").write_text(_readme(plans, summary))

    # annotate the findings: per block fit, parameters, tolerance; per row the kit's status
    for fi, row in enumerate(rows):
        mine = [p for p in plans if p["row"] == fi]
        listed = row.get("computed", {}).get("blocks") or []
        for p, b in zip(mine, listed):
            b.update({"a": p["a_fit"], "b": p["b_fit"], "max_abs_resid": p["hit"].get("max_abs_resid"),
                      "tolerance": float(p["tol"].max()), "kit_block": p["id"],
                      "clipped_indices": sorted((p["hit"].get("extra") or {}).get("clipped_indices") or [])})
            if "a" in p and p["lang"]:
                b["replay_params"] = {"a": p["a"], "b": p["b"], "decimals": p["decimals_of_params"],
                                      "form": "a + b * draw", "printed_as": p.get("rule", "round"),
                                      "clipped_at_bound": p.get("clipped_at_bound", 0),
                                      "misses_printed_precision_by_steps": p.get("excess")}
        row.setdefault("computed", {})["replay_kit"] = {
            "dir": summary["dir"], "blocks": [p["id"] for p in mine],
            "all_reproduced": summary["all_reproduced"],
            "python": (summary.get("python") or {}).get("summary"),
            "r": (summary.get("r") or {}).get("summary"),
            "octave": (summary.get("octave") or {}).get("summary"),
            "not_replayable": [p["id"] for p in mine if p["lang"] is None]}
    return summary


def _readme(plans: list[dict], summary: dict) -> str:
    def res(k):
        c = summary.get(k)
        return "not applicable" if c is None else (c.get("summary") or c.get("error") or f"exit {c.get('exit')}")
    lines = ["# Replay kit (generated)", "",
             "Generated by `rngdetect` from the screen's own fits; checked when it was written. It regenerates",
             "every value the screen matched in this paper, one block at a time, with plain NumPy / R / MATLAB.",
             "It is a starting point for a reproduction write-up, not one: it does not look for derived",
             "columns, neighbouring blocks or other tables, and it does not judge what the paper says.", "",
             "| check | result |", "|---|---|",
             f"| emitted `replay.py` = the detector's stream definitions | {summary.get('translation_ok')} |",
             f"| `python replay.py` | {res('python')} |",
             f"| `Rscript replay.R` | {res('r')} |",
             f"| `octave replay.m` | {res('octave')} |", "",
             "| block | where | generator, seed | stream positions | map | values |", "|---|---|---|---|---|---|"]
    for p in plans:
        mp = (f"`{_lit(p['a'])} + {_lit(p['b'])} * {_family_word(p['spec'])}`" if "a" in p and p["lang"]
              else p.get("why_not", ""))
        note = (f"; printed as {p['rule']}()" if p.get("rule", "round") != "round" else "")
        note += (f"; {p['clipped_at_bound']} held at the column's bound" if p.get("clipped_at_bound") else "")
        note += (f"; best map misses by {p['excess']:.2f} rounding steps" if p.get("excess") else "")
        lines.append(f"| {p['id']} | {_describe(p['hit'])} | `{p['spec'].name}`, {p['seed']} | "
                     f"{p['offset']}-{p['offset'] + p['n'] - 1} | {mp} | {int(p['claimed'].sum())} claimed{note} |")
    lines += ["", "Notes:",
              "- `published` is the value as the screen read it. For tables, `cell_text` in `published_values.csv`",
              "  is the printed cell; check it (a decimal comma such as `0,343` may have been read as 343).",
              "- Each block reseeds; consecutive stream positions mean one program drew them in order.",
              "- `tolerance` is half the rounding step of each printed value. `rule` says whether the printed",
              "  value is round(), floor() or ceil() of the generated one. `fit_tolerance` is the screen's own",
              "  acceptance (1.5 x precision or 1e-4 x the column's range); values past the printed precision",
              "  but within it are counted separately. `note` says why a listed value is not claimed.", ""]
    return add_important("\n".join(lines))
