"""Turn hits into an outline of the generating calls and a point-by-point table, PubPeer style.

`replay_script` is an outline for a reader: one call per matched block, parameters to 6 significant
digits, with comments for what a single call cannot show (draws consumed before the block, a
negative scale). The runnable code that regenerates the values exactly is the replay kit
(`replay_kit.py`)."""

from __future__ import annotations

from collections import defaultdict

from ..generators import SPEC_BY_NAME

_PRELUDE = {
    "numpy_legacy": "import numpy as np\nnp.random.seed({seed})",
    "numpy_pcg64": "import numpy as np\nrng = np.random.default_rng({seed})",
    "numpy_mt19937": "import numpy as np\nrng = np.random.Generator(np.random.MT19937({seed}))",
    "python_random": "import random\nrandom.seed({seed})",
    "r_mt": "set.seed({seed})",
    "matlab": "rng({seed});  % MATLAB",
    "matlab_v5": "rand('state',{seed}); randn('state',{seed});  % MATLAB legacy v5 generators (rand and randn seeded separately)",
    "matlab_v4": "rand('seed',{seed}); randn('seed',{seed});  % MATLAB legacy v4 generator (rand and randn seeded separately)",
    "stata_mt64": "set seed {seed}  // Stata 14+ (mt64)",
    "stata_kiss32": "version 13\nset seed {seed}  // Stata 13 or earlier (kiss32)",
    "vba_randomize": "Rnd -1: Randomize {seed}   ' VBA",
    "vba_randomize_fresh": "Randomize {seed}   ' VBA, first seeding after Excel starts",
    "vba_rnd_neg": "x = Rnd(-{seed})   ' VBA: this is already the first draw",
    "vba_fresh": "' VBA: no Randomize, a freshly started Excel session",
    "atp_win": "' Excel for Windows: Data > Data Analysis > Random Number Generation, Random Seed {seed}",
    "atp_mac": "' Excel for Mac: Data > Data Analysis > Random Number Generation, Random Seed {seed}",
    "spss_mc": "SET RNG=MC SEED={seed}.  * SPSS (MC generator; {seed} = 2000000 is also a fresh session)",
    "spss_mt": "SET RNG=MT MTINDEX={seed}.  * SPSS (Mersenne Twister)",
}

_CALL = {
    ("numpy_legacy", "normal"): "np.random.normal({loc}, {scale}, {n})",
    ("numpy_legacy", "uniform"): "np.random.uniform({lo}, {hi}, {n})",
    ("numpy_pcg64", "normal"): "rng.normal({loc}, {scale}, {n})",
    ("numpy_pcg64", "uniform"): "rng.uniform({lo}, {hi}, {n})",
    ("numpy_mt19937", "normal"): "rng.normal({loc}, {scale}, {n})",
    ("numpy_mt19937", "uniform"): "rng.uniform({lo}, {hi}, {n})",
    ("python_random", "normal"): "[random.gauss({loc}, {scale}) for _ in range({n})]",
    ("python_random", "normalvariate"): "[random.normalvariate({loc}, {scale}) for _ in range({n})]",
    ("python_random", "uniform"): "[random.uniform({lo}, {hi}) for _ in range({n})]",
    ("r_mt", "normal"): "rnorm({n}, {loc}, {scale})",
    ("r_mt", "uniform"): "runif({n}, {lo}, {hi})",
    ("matlab", "normal"): "{loc} + {scale}*randn({n},1)",
    **{(g, f): c for g in ("matlab_v5", "matlab_v4") for f, c in (
        ("normal", "{loc} + {scale}*randn({n},1)"),
        ("uniform", "{lo} + ({hi}-{lo})*rand({n},1)"))},
    ("stata_mt64", "normal"): "generate x = rnormal({loc}, {scale})  // {n} obs",
    ("stata_mt64", "invnormal"): "generate x = {loc} + {scale}*invnormal(runiform())  // {n} obs",
    ("stata_mt64", "uniform"): "generate x = runiform({lo}, {hi})  // {n} obs",
    ("stata_kiss32", "normal"): "generate x = rnormal({loc}, {scale})  // {n} obs",
    ("stata_kiss32", "invnormal"): "generate x = {loc} + {scale}*invnorm(uniform())  // {n} obs",
    ("stata_kiss32", "uniform"): "generate x = {lo} + ({hi}-{lo})*uniform()  // {n} obs",
    ("vba_randomize", "uniform"): "For i = 1 To {n}: x = {lo} + ({hi} - {lo}) * Rnd: Next",
    ("vba_randomize", "invnormal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_randomize", "normal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_randomize_fresh", "uniform"): "For i = 1 To {n}: x = {lo} + ({hi} - {lo}) * Rnd: Next",
    ("vba_randomize_fresh", "invnormal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_randomize_fresh", "normal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_rnd_neg", "uniform"): "For i = 1 To {n}: x = {lo} + ({hi} - {lo}) * Rnd: Next",
    ("vba_rnd_neg", "invnormal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_rnd_neg", "normal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_fresh", "uniform"): "For i = 1 To {n}: x = {lo} + ({hi} - {lo}) * Rnd: Next",
    ("vba_fresh", "invnormal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    ("vba_fresh", "normal"): "For i = 1 To {n}: x = {loc} + {scale} * WorksheetFunction.Norm_S_Inv(Rnd): Next",
    **{(g, f): c for g in ("atp_win", "atp_mac") for f, c in (
        ("uniform", "' Distribution: Uniform, Between {lo} and {hi}, Number of Random Numbers {n}"),
        ("bisect", "' Distribution: Normal, Mean {loc}, Standard deviation {scale}, Number of Random Numbers {n}"),
        ("normal", "' Distribution: Normal, Mean {loc}, Standard deviation {scale}, Number of Random Numbers {n}"))},
    **{(g, f): c for g in ("spss_mc", "spss_mt") for f, c in (
        ("uniform", "COMPUTE x = RV.UNIFORM({lo}, {hi}).  * {n} cases"),
        ("normal", "COMPUTE x = RV.NORMAL({loc}, {scale}).  * {n} cases"))},
}


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def replay_script(hits: list[dict]) -> str:
    """Hits (dicts) for one file. Groups by generator+seed; lists blocks in stream order.

    Parameters are given in data units when the axis was calibrated, otherwise in the raw
    coordinate units of the source (PDF points, pixels), which is stated explicitly.
    """
    by = defaultdict(list)
    for h in hits:
        by[(h["generator"].split(":")[0], h["seed"])].append(h)
    out = []
    for (gen, seed), hs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        hs = sorted(hs, key=lambda h: (h["offset"]))
        out.append(f"# ---- {gen}, seed {seed}: {len(hs)} matched block(s) ----")
        out.append(_PRELUDE[gen].format(seed=seed))
        pos = 0
        for h in hs:
            spec = SPEC_BY_NAME[h["generator"]]
            units = "data units" if h["loc"] is not None else "source coordinate units"
            if h["loc"] is not None:
                loc, slope = h["loc"], h["scale"]
            else:
                loc, slope = h["a"], h["b"]
            if h.get("kind") == "paired":
                ex = h.get("extra") or {}
                n = ex.get("n_drawn", h["n"])
                def one(a, b):
                    if spec.family == "normal":
                        return _CALL.get((gen, spec.variant), _CALL[(gen, "normal")]).format(loc=_fmt(a), scale=_fmt(abs(b)), n=n)
                    lo, hi = sorted((a, a + b))
                    return _CALL[(gen, "uniform")].format(lo=_fmt(lo), hi=_fmt(hi), n=n)
                cx, cy = one(ex["ax"], ex["bx"]), one(ex["ay"], ex["by"])
                lay = ex.get("layout", "xy")
                if lay in ("xy", "yx"):
                    first, second = (("x", cx), ("y", cy)) if lay == "xy" else (("y", cy), ("x", cx))
                    call = f"{first[0]} = {first[1]}\n{second[0]} = {second[1]}"
                else:
                    call = f"# x and y interleaved ({lay}): draws alternate between the axes\nx, y = {cx}, {cy}"
                call += (f"   # {ex.get('matched')} of {n} points matched as (x, y) pairs; "
                         f"coordinates in {units}" + ("; negative slope = image y grows downward" if ex["by"] < 0 else ""))
            elif h.get("kind") == "trend":
                ex = h.get("extra") or {}
                cov = ex.get("covariate", "x")
                terms = " + ".join(_fmt(c) + (f"*{cov}**{k}" if k > 1 else f"*{cov}" if k == 1 else "")
                                   for k, c in enumerate(ex.get("trend_coef", [])))
                fam = "normal" if spec.family == "normal" else "uniform"
                draws = (_CALL.get((gen, spec.variant), _CALL[(gen, "normal")]).format(loc=0, scale=_fmt(abs(slope)), n=h["n"]) if fam == "normal"
                         else _CALL[(gen, "uniform")].format(lo=0, hi=_fmt(abs(slope)), n=h["n"]))
                sign = "-" if slope < 0 else "+"
                call = f"{h['axis']} = {terms} {sign} {draws}   # trend of degree {ex.get('trend_degree')} plus seeded noise"
            elif spec.family == "normal":
                call = _CALL.get((gen, spec.variant), _CALL[(gen, "normal")]).format(loc=_fmt(loc), scale=_fmt(abs(slope)), n=h["n"])
            else:
                lo, hi = sorted((loc, loc + slope))
                call = _CALL[(gen, "uniform")].format(lo=_fmt(lo), hi=_fmt(hi), n=h["n"])
            if slope < 0 and h.get("kind") not in ("paired", "trend"):
                call += ("  # negative scale (e.g. PDF y grows downward): the matched values are "
                         f"{_fmt(loc)} - {_fmt(abs(slope))} * (standard draws), the mirror image of this call")
            before = []
            if spec.alignment == "odd":
                before.append("one uniform draw")
            if spec.word_shift:
                before.append("an odd number of 32-bit draws (shuffle/randint/choice)")
            where = f"{h['locator']} {h['family']} axis {h['axis']} [{h['scope']}] obs[{h['obs_start']}:{h['obs_end']}]"
            gap = ""
            if h["offset"] > pos:
                gap = f"  # {h['offset'] - pos} draw(s) of this stream consumed " + ("in between" if pos else "before this block")
            if before:
                gap += f"  # stream {h['generator']}: after seeding, {' and '.join(before)} come first"
            out.append(f"# stream position {h['offset']}: {where} ({units}; tier {h['tier']}, "
                       f"n={h['n']}, max|resid|={h['max_abs_resid']:.2e}){gap}")
            out.append(call)
            pos = h["offset"] + (2 * (h.get("extra") or {}).get("n_drawn", h["n"]) if h.get("kind") == "paired" else h["n"])
        out.append("")
    return "\n".join(out)


def comparison_table(h: dict, limit: int | None = None) -> str:
    rows = ["index\tobserved\tgenerated\tresidual"]
    obs, gen = h["observed"], h["generated"]
    du = h.get("observed_data_units")
    if du:
        rows[0] = "index\tobserved(coord)\tobserved(data)\tgenerated(coord)\tresidual"
    n = len(obs) if limit is None else min(limit, len(obs))
    for i in range(n):
        if du:
            rows.append(f"{h['obs_start'] + i}\t{obs[i]:.6f}\t{du[i]:.6f}\t{gen[i]:.6f}\t{obs[i] - gen[i]:+.2e}")
        else:
            rows.append(f"{h['obs_start'] + i}\t{obs[i]:.6f}\t{gen[i]:.6f}\t{obs[i] - gen[i]:+.2e}")
    if n < len(obs):
        rows.append(f"... ({len(obs) - n} more)")
    return "\n".join(rows)
