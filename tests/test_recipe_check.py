from rngdetect.report import recipe_check as rc

def readme(lang, code):
    return f"# T\n\n## Finding\n\n```{lang}\n{code}```\n\nRun it:\n\n```\n10 of 10 claimed cells reproduced\n```\n\n## Next\n"


def test_recipe_is_the_first_code_block_of_finding():
    assert rc.recipe(readme("python", "x = 1\n")) == ("python", "x = 1\n")
    assert rc.recipe("# T\n\n## Paper\n\n```python\nx\n```\n") is None


def test_elisions_found_and_matlab_continuation_allowed():
    assert rc.elisions("matlab", "% ... 17 more columns, constants in PARAMS (replay.py) ...\n")
    assert rc.elisions("python", "x = f()  # Cell 1 ... Cell 72\n")
    assert rc.elisions("python", "# the other blocks the same way\n")
    assert not rc.elisions("matlab", "T = [6 + 6*U(:,1), ...   % weight\n     7];\n")
    assert rc.elisions("matlab", "T = [1, ...   % rows 1 ... 9\n")
    assert not rc.elisions("python", "y = x[..., 0]\n")


def test_problems_runs_the_block(tmp_path):
    (tmp_path / "README.md").write_text(readme("python", "import numpy as np\nprint(np.round(np.random.RandomState(0).rand(3), 3))\n"))
    assert rc.problems(tmp_path) == []
    (tmp_path / "README.md").write_text(readme("python", "print(np.zeros(2))\n"))
    assert "does not run" in rc.problems(tmp_path)[0]
    assert rc.problems(tmp_path, run_code=False) == []


def test_head_of_a_long_program(tmp_path):
    head = "x = 1\n# first 1 of 140 lines; the full program is generate.py\n"
    (tmp_path / "README.md").write_text(readme("python", head))
    assert "not in the repo" in rc.problems(tmp_path)[0]
    (tmp_path / "generate.py").write_text("x = 1\n")
    assert rc.problems(tmp_path) == []
    (tmp_path / "generate.py").write_text("print(undefined)\n")
    assert "does not run" in rc.problems(tmp_path)[0]
    (tmp_path / "generate.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text(readme("python", head.replace("140", "60")))
    assert "give the whole program" in rc.problems(tmp_path)[0]
