"""Screen the synthetic cases and compare with the manifest. Usage: python benchmark/run_benchmark.py OUT_DIR"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rngdetect.screen import screen_file

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/out")
manifest = json.loads((OUT / "manifest.json").read_text())
rows = []
n_pass = 0
for name, exp in manifest.items():
    res = screen_file(OUT / name)
    hits = res["hits"]
    best = min((h["tier"] for h in hits), default=None)
    strong = [h for h in hits if h["tier"] <= 2]
    if exp["expect"] == "hit":
        ok_hits = [h for h in hits if h["seed"] == exp["seed"] and h["generator"].startswith(exp["generator"])
                   and h["tier"] <= exp.get("max_tier", 2) and (exp.get("kind") is None or h["kind"] == exp["kind"])]
        ok = len(ok_hits) >= exp.get("min_hits", 1)
    elif exp["expect"] == "miss":
        ok = not strong
    else:
        ok = res["error"] is None
    n_pass += ok
    top = sorted(hits, key=lambda h: (h["tier"], -h["n"]))[:1]
    t = top[0] if top else {}
    rows.append((name, exp["expect"], "PASS" if ok else "FAIL", best, len(hits), t.get("generator"), t.get("seed"),
                 t.get("n"), t.get("kind"), res["seconds"], res["error"]))
print(f"{'case':32s} {'expect':6s} {'result':6s} {'tier':5s} {'hits':5s} {'generator':28s} {'seed':6s} {'n':5s} {'kind':7s} {'s':6s}")
for r in rows:
    print(f"{r[0]:32s} {r[1]:6s} {r[2]:6s} {str(r[3]):5s} {r[4]:<5d} {str(r[5]):28s} {str(r[6]):6s} {str(r[7]):5s} {str(r[8]):7s} {r[9]:<6}" + (f" ERROR {r[10]}" if r[10] else ""))
print(f"\n{n_pass}/{len(rows)} cases as expected")
