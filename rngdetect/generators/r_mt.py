"""R's default RNG: set.seed(n) with Mersenne-Twister and Inversion normals.

rnorm by inversion consumes exactly two uniforms per normal, so an odd number of prior
runif draws shifts the pairing: even/odd streams again. Streams are produced by Rscript at
index-build time and cached, so screening needs no R.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

_R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
family <- args[1]; alignment <- args[2]; length <- as.integer(args[3]); out <- args[4]
seeds <- as.integer(readLines(args[5]))
con <- file(out, "wb")
for (s in seeds) {
  set.seed(s)
  if (family == "uniform") {
    v <- runif(length)
  } else {
    if (alignment == "odd") runif(1)
    v <- rnorm(length)
  }
  writeBin(as.double(v), con, size = 8, endian = "little")
}
close(con)
"""


def rscript_available() -> bool:
    return shutil.which("Rscript") is not None


def generate_many(family: str, alignment: str, seeds: list[int], length: int) -> np.ndarray:
    if not rscript_available():
        raise RuntimeError("Rscript not found; R streams cannot be generated on this machine")
    with tempfile.TemporaryDirectory() as td:
        script = os.path.join(td, "gen.R")
        seedf = os.path.join(td, "seeds.txt")
        out = os.path.join(td, "streams.bin")
        with open(script, "w") as f:
            f.write(_R_SCRIPT)
        with open(seedf, "w") as f:
            f.write("\n".join(str(s) for s in seeds) + "\n")
        subprocess.run(["Rscript", "--vanilla", script, family, alignment, str(length), out, seedf],
                       check=True, capture_output=True)
        arr = np.fromfile(out, dtype="<f8")
    return arr.reshape(len(seeds), length)


def generate(family: str, alignment: str, seed: int, length: int) -> np.ndarray:
    return generate_many(family, alignment, [seed], length)[0]
