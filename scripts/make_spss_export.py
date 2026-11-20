"""Write scripts/spss_export_streams.sps: plain SPSS syntax that saves SPSS's random streams.

SPSS's generators are not reimplemented: IBM does not document either of SPSS's generators (MC, the
"SPSS 12 compatible" default, and MT, the Mersenne Twister) exactly enough to reimplement, and
there is no SPSS on the screening machine. Someone with IBM SPSS Statistics runs the syntax once;
the saved streams are then indexed as they are (`rngdetect/generators/spss.py`, like the MATLAB randn
and Stata rnormal exports), for the exported seeds only.

The syntax is generated block by block, with no macros and no constructed file names, so that it
runs the same in every SPSS version from 13 on.

    python scripts/make_spss_export.py            # rewrites scripts/spss_export_streams.sps
"""

from pathlib import Path

L = 16000                                            # = rngdetect.config.RAW_LENGTH
SPSS_DEFAULT = 2000000                               # SET SEED and SET MTINDEX default
SEEDS = [SPSS_DEFAULT, 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 42, 100, 123, 321, 999, 1000, 1234, 4321, 9999,
         12345, 54321, 31415, 123456, 1234567, 12345678, 123456789, 987654321, 20000, 200000, 20000000,
         2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 666, 777]
FUNCS = [("rvuniform", "RV.UNIFORM(0,1)"), ("rvnormal", "RV.NORMAL(0,1)"),
         ("uniform", "UNIFORM(1)"), ("normal", "NORMAL(1)")]


def block(name: str, expr: str, setup: list[str]) -> list[str]:
    return setup + ["INPUT PROGRAM.", f"LOOP #i = 1 TO {L}.", f"COMPUTE v = {expr}.", "END CASE.", "END LOOP.",
                    "END FILE.", "END INPUT PROGRAM.", f"SAVE OUTFILE='{name}.sav'.", ""]


lines = [
    "* rngdetect: export SPSS random-number streams.",
    "* Run in IBM SPSS Statistics 13 or later, in a FRESHLY STARTED session (the first block",
    "* records what an untouched session produces).",
    "*",
    "* 1. Make an empty folder and put its path in the CD line below.",
    "* 2. Open this file in a syntax window and choose Run > All (a few minutes).",
    f"* 3. It writes {2 + 8 * len(SEEDS)} small .sav files (about {round((2 + 8 * len(SEEDS)) * L * 8 / 1e6) + 5} MB). Zip the folder and send it back,",
    "*    with your SPSS version (Help > About).",
    "*",
    f"* Each file holds one variable v with {L} draws:",
    "*   spss_session_rvuniform / spss_session_rvnormal   the session as started, no SET commands;",
    "*   spss_<mc|mt>_<function>_<seed>                    after SET RNG, SET SEED and SET MTINDEX.",
    "* Functions: rvuniform = RV.UNIFORM(0,1), rvnormal = RV.NORMAL(0,1), uniform = UNIFORM(1),",
    "* normal = NORMAL(1).",
    "",
    "CD 'C:\\rngdetect_spss_export'.",
    "",
]
lines += block("spss_session_rvuniform", "RV.UNIFORM(0,1)", [])
lines += block("spss_session_rvnormal", "RV.NORMAL(0,1)", [])
for gen in ("MC", "MT"):
    for seed in SEEDS:
        for fn, expr in FUNCS:
            lines += block(f"spss_{gen.lower()}_{fn}_{seed}", expr,
                           [f"SET RNG = {gen}.", f"SET SEED = {seed}.", f"SET MTINDEX = {seed}."])
lines += ["NEW FILE.", "* done."]
out = Path(__file__).with_name("spss_export_streams.sps")
out.write_text("\r\n".join(lines) + "\r\n")
print(out, len(lines), "lines;", 2 + 8 * len(SEEDS), "streams;", len(SEEDS), "seeds")
