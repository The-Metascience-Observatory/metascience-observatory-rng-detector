"""Run every case's replay.py; exit non-zero if any published cell fails to reproduce."""

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
failed = []
for script in sorted(root.glob("*/replay.py")):
    print(f"=== {script.parent.name}")
    r = subprocess.run([sys.executable, script.name], cwd=script.parent, capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr)
    if r.returncode:
        failed.append(script.parent.name)
print(f"\n{len(failed)} case(s) failed: {', '.join(failed)}" if failed else "\nall cases reproduce")
sys.exit(1 if failed else 0)
