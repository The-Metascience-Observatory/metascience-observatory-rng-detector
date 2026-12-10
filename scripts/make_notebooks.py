"""Write walkthrough.ipynb into a reproduction repo: a Colab notebook that steps through the README's
Finding program and then checks every published cell with the repo's replay.py.

The notebook is self-contained: its hidden setup cell writes the repo's data files and replay.py, so it
runs in Colab without cloning the (private) repo. Python Finding code runs as written, split into steps;
MATLAB Finding code is shown and each line runs as a NumPy translation, using replay.py's generator
for randn; R Finding code runs in R through rpy2's %%R (preinstalled in Colab).

    python scripts/make_notebooks.py REPO [REPO ...] [--execute] [--out-dir DIR]

--execute runs the notebook in a scratch folder (never in the repo) and saves the outputs, so the
notebook opens in Colab already showing them.
"""
from __future__ import annotations

import argparse
import ast
import base64
import re
import shutil
import sys
import tempfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rngdetect.report import recipe_check  # noqa: E402

ORG = "Metascience-Observatory-Reproductions"
OUTPUTS = {"compare.csv", "not_reproduced.csv", "requirements.txt"}
MAX_EMBED = 3_000_000                      # bytes of data files embedded in the setup cell
SHOW = '''\
import numpy as np

def show(name, v):
    """Print a value the step just made: arrays as their first 10 values."""
    a = np.asarray(v) if not isinstance(v, (str, dict)) else v
    if isinstance(a, np.ndarray) and a.ndim and a.size > 1:
        head = np.array2string(a.ravel()[:10], precision=6, separator=", ", max_line_width=100)
        more = f"  ... {a.size - 10} more" if a.size > 10 else ""
        print(f"{name}  ({a.size} values): {head}{more}")
    elif isinstance(a, (list, tuple)):
        print(f"{name}  ({len(a)} values): {list(a)[:10]}{'  ...' if len(a) > 10 else ''}")
    else:
        print(f"{name} = {a}")
'''


# --------------------------------------------------------------------------- README pieces
def section(readme: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}[^\n]*\n(.*?)(?=^## |\Z)", readme, re.S | re.M)
    return m.group(1).strip() if m else ""


def summary(readme: str) -> str:
    m = re.search(r"\*\*Summary\*\*\s*\n(.*?)(?=^## |\Z)", readme, re.S | re.M)
    return m.group(1).strip() if m else ""


def finding_text(readme: str) -> tuple[str, str]:
    """Text before and after the Finding code block (no tables, no sub-sections)."""
    body = section(readme, "Finding")
    body = re.split(r"^### ", body, flags=re.M)[0]
    parts = re.split(r"```[^\n]*\n.*?```", body, maxsplit=1, flags=re.S)
    before = parts[0].strip()
    after = parts[1].strip() if len(parts) > 1 else ""
    after = re.sub(r"<table>.*?</table>", "", after, flags=re.S).strip()
    return before, after


# --------------------------------------------------------------------------- Python steps
def py_steps(code: str) -> list[tuple[str, str]]:
    """Split at blank lines; a block's leading comment lines become its heading."""
    blocks, cur = [], []
    for line in code.rstrip().splitlines():
        if line.strip() == "" and cur:
            blocks.append(cur); cur = []
        elif line.strip():
            cur.append(line)
    if cur:
        blocks.append(cur)
    steps = []
    for b in blocks:
        head = []
        while b and b[0].lstrip().startswith("#"):
            head.append(b.pop(0).lstrip("# ").rstrip())
        if not b:                                   # a comment-only block heads the next one
            steps.append((" ".join(head), ""))
            continue
        if steps and steps[-1][1] == "":
            head = [steps.pop()[0]] + head
        steps.append((" ".join(h for h in head if h), "\n".join(b)))
    return steps


def assigned(code: str) -> list[str]:
    """Expressions to show after a step: names and constant-key subscripts it assigns."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []

    def add(t):
        if isinstance(t, ast.Name):
            out.append(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                add(e)
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and isinstance(t.slice, ast.Constant):
            out.append(f"{t.value.id}[{t.slice.value!r}]")
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                add(t)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            add(node.target)
    seen = []
    for x in out:
        if x not in seen and not x.startswith("_"):
            seen.append(x)
    return seen


def with_show(code: str) -> str:
    names = assigned(code)
    tail = "".join(f"\nshow({n!r}, {n})" for n in names if n not in ("n",))
    return code + ("\n" + tail if tail else "")


# --------------------------------------------------------------------------- MATLAB lines
def find_randn(replay: str) -> str | None:
    for name in re.findall(r"^def (\w*randn\w*)\(", replay, re.M):
        return name
    return None


def matlab_to_py(line: str, randn_fn: str | None, state: dict) -> str | None:
    """Translate one simple MATLAB statement; None if it is beyond this translator."""
    code, _, comment = line.partition("%")
    code = code.strip().rstrip(";").strip()
    comment = comment.strip()
    if not code:
        return f"# {comment}" if comment else ""
    m = re.fullmatch(r"rng\(\s*(?:'default'|\"default\"|(\d+))\s*(?:,\s*'twister')?\s*\)", code)
    if m:
        state["seed"] = int(m.group(1)) if m.group(1) else 5489
        return f"seed = {state['seed']}" + (f"  # {comment}" if comment else "")
    py = code
    m = re.fullmatch(r"(\w+)\s*=\s*randn\(\s*(\d+)\s*(?:,\s*1\s*)?\)", py)
    if m:
        if not randn_fn:
            return None
        return f"{m.group(1)} = replay.{randn_fn}({m.group(2)}, seed=seed)" + (f"  # {comment}" if comment else "")
    m = re.fullmatch(r"(\w+)\s*=\s*rand\(\s*(\d+)\s*(?:,\s*1\s*)?\)", py)
    if m:
        return (f"{m.group(1)} = np.random.RandomState(seed).random_sample({m.group(2)})"
                + (f"  # {comment}" if comment else ""))
    py = re.sub(r"(\w+)\((\d+):(\d+)\)", lambda k: f"{k.group(1)}[{int(k.group(2)) - 1}:{k.group(3)}]", py)
    py = re.sub(r"\bround\(", "mround(", py)
    py = re.sub(r"\b(floor|ceil|abs|sqrt|exp|log)\(", r"np.\1(", py)
    py = py.replace(".*", "*").replace("./", "/").replace(".^", "**").replace("^", "**")
    if re.search(r"[{}']|\bend\b|:\)|\(\s*:", py) or re.search(r"\w\(", re.sub(r"\b(np\.\w+|mround)\(", "", py)):
        return None
    try:
        ast.parse(py)
    except SyntaxError:
        return None
    return py + (f"  # {comment}" if comment else "")


# --------------------------------------------------------------------------- notebook
def data_files(repo: Path) -> dict[str, str]:
    files, size = {}, 0
    for p in sorted(repo.iterdir()):
        if p.is_file() and p.suffix in (".csv", ".txt", ".tsv") and p.name not in OUTPUTS:
            t = p.read_text(encoding="utf-8", errors="replace")
            size += len(t)
            files[p.name] = t
    if size > MAX_EMBED:
        raise SystemExit(f"{repo.name}: data files are {size} bytes, over {MAX_EMBED}")
    return files


def setup_cell(repo: Path) -> str:
    files = data_files(repo)
    files["replay.py"] = (repo / "replay.py").read_text(encoding="utf-8")
    lines = ["# @title Setup: writes the paper's published values and replay.py { display-mode: \"form\" }",
             "# Run this first. It needs nothing beyond Colab's own NumPy, SciPy and pandas.",
             "from pathlib import Path", "FILES = {"]
    for name, text in files.items():
        lines.append(f"    {name!r}: {text!r},")
    lines += ["}", "for name, text in FILES.items():", "    Path(name).write_text(text, encoding='utf-8')",
              "print('wrote', ', '.join(FILES))", "", SHOW]
    return "\n".join(lines)


def overlay_md(repo: Path) -> nbformat.NotebookNode | None:
    pngs = sorted((repo / "overlays").glob("*.png")) if (repo / "overlays").is_dir() else []
    if not pngs:
        return None
    att, body = {}, ["## Figure overlays", "",
                     "Red ring: published point the generator reproduces; black `+`: the generated value.", ""]
    for p in pngs:
        att[p.name] = {"image/png": base64.b64encode(p.read_bytes()).decode()}
        body += [f"![{p.stem}](attachment:{p.name})", ""]
    cell = new_markdown_cell("\n".join(body))
    cell["attachments"] = att
    return cell


def build(repo: Path) -> nbformat.NotebookNode:
    readme = (repo / "README.md").read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", readme, re.M).group(1)
    lang, code = recipe_check.recipe(readme)
    replay = (repo / "replay.py").read_text(encoding="utf-8")
    before, after = finding_text(readme)
    paper = section(readme, "Paper")
    important = section(readme, "Important")
    url = f"https://github.com/{ORG}/{repo.name}"

    cells = [new_markdown_cell(
        f"# {title}\n\n{paper}\n\n**Summary**\n\n{summary(readme)}\n\n"
        f"**How to use this notebook.** Run the cells in order (Shift+Enter, or Runtime > Run all). "
        f"The first cell writes the paper's published values; the *Step through* cells regenerate them "
        f"from the random-number generator one block at a time; the *Check* cells compare every "
        f"published cell with the generated one.\n\nFull write-up and scripts: [{repo.name}]({url})\n\n"
        f"> {important}")]
    cells.append(new_code_cell(setup_cell(repo)))
    cells.append(new_markdown_cell("## Step through the generation\n\n" + before))

    if lang == "python":
        for head, body in py_steps(code):
            if head:
                cells.append(new_markdown_cell(f"**{head}**"))
            if body:
                cells.append(new_code_cell(with_show(body)))
    elif lang == "r":
        cells.append(new_code_cell("%load_ext rpy2.ipython"))
        for head, body in py_steps(code):
            if head:
                cells.append(new_markdown_cell(f"**{head}**"))
            if body:
                cells.append(new_code_cell("%%R\n" + body))
    else:                                          # MATLAB: show, then translate line by line
        cells.append(new_markdown_cell("The program in MATLAB, as in the README:\n\n```matlab\n"
                                       + code.rstrip() + "\n```\n\nColab cannot run MATLAB. Each line "
                                       "below is the same statement in NumPy; MATLAB's `randn` is "
                                       "rebuilt by `replay.py` from MATLAB's Mersenne Twister stream."))
        randn_fn = find_randn(replay)
        state: dict = {}
        prelude = ("import importlib, replay\nimportlib.reload(replay)\n\n"
                   "def mround(x):\n    \"\"\"MATLAB round: halves away from zero.\"\"\"\n"
                   "    return np.sign(x) * np.floor(np.abs(x) + 0.5)")
        cells.append(new_code_cell(prelude))
        failed = False
        for line in code.rstrip().splitlines():
            if not line.strip():
                continue
            py = matlab_to_py(line, randn_fn, state)
            if py is None:
                failed = True
                break
            if py.startswith("#") or not py:
                continue
            cells.append(new_markdown_cell(f"MATLAB: `{line.split('%')[0].strip()}`"))
            cells.append(new_code_cell(with_show(py)))
        if failed:                                  # fall back: the check below does the work
            cells = [c for c in cells if c.get("source") != prelude]
            cells.append(new_markdown_cell("This program is beyond the notebook's line-by-line "
                                           "translation; the check below runs the whole recipe."))
    if after:
        cells.append(new_markdown_cell(after))

    cells.append(new_markdown_cell("## Check every published cell\n\n`replay.py` regenerates every "
                                   "reproduced cell, compares it with the published value and writes "
                                   "`compare.csv`. Its last line is the count."))
    cells.append(new_code_cell("!python replay.py"))
    cells.append(new_code_cell(
        "import pandas as pd\npd.set_option('display.max_rows', 30)\n"
        "cmp = pd.read_csv('compare.csv')\nprint(len(cmp), 'cells compared')\ncmp"))
    ov = overlay_md(repo)
    if ov:
        cells.append(ov)
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    return nb


def execute(nb: nbformat.NotebookNode, timeout: int = 600) -> nbformat.NotebookNode:
    from nbclient import NotebookClient
    with tempfile.TemporaryDirectory() as tmp:
        NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
    return nb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+", type=Path)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out-dir", type=Path, help="write <repo>.ipynb here instead of REPO/walkthrough.ipynb")
    a = ap.parse_args()
    for repo in a.repos:
        nb = build(repo.resolve())
        if a.execute:
            nb = execute(nb)
        out = (a.out_dir / f"{repo.resolve().name}.ipynb") if a.out_dir else repo / "walkthrough.ipynb"
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
