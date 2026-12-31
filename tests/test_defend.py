import hashlib
import json
import sys

import numpy as np
import pymupdf
import pytest

from rngdetect import defend


def example():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((6, 60))
    a = 0.1 + z * 0.01
    w = np.r_[0.0, np.arange(1, 60) / 100]
    for i, delay in [(1, 0), (2, 9), (3, 32), (4, 0)]:
        a[i, delay:] += w[:60-delay]
    return a, z


def test_residuals_and_controls():
    a, z = example()
    q = defend.residual_probe(a, z, 0, 1)
    assert q["flat"] == [5]
    assert q["delayed"] == [{"row": 2, "lag": 9}, {"row": 4, "lag": 0}]
    assert q["unexplained"] == [3]
    a[2, -1] += .01
    assert defend.residual_probe(a, z, 0, 1)["unexplained"] == [2, 3]
    with pytest.raises(ValueError, match="Calibration"):
        defend.residual_probe(a, np.roll(z, 1, axis=1), 0, 1)
    with pytest.raises(ValueError, match="no detectable"):
        defend.residual_probe(a, z, 0, 5)


@pytest.mark.parametrize("bad", ["nan", "shape", "same", "constant", "atol"])
def test_bad_probe(bad):
    a, z = example()
    if bad == "nan":
        a[2, 2] = np.nan
    if bad == "shape":
        z = z[:, :-1]
    if bad == "constant":
        z[0] = 0.
    with pytest.raises(ValueError):
        defend.residual_probe(a, z, 0, int(bad != "same"), atol=0 if bad == "atol" else 1e-12)


@pytest.mark.parametrize("index", [False, 0.0, -1, 6])
def test_invalid_channel(index):
    a, z = example()
    with pytest.raises(ValueError, match="distinct valid"):
        defend.residual_probe(a, z, index, 1)


def test_calibration_needs_measurable_variation():
    a, z = example()
    a[0] = 0.1
    with pytest.raises(ValueError, match="detectable noise"):
        defend.residual_probe(a, z, 0, 1)


@pytest.fixture
def plan(tmp_path):
    file = tmp_path / "methods.txt"
    file.write_text("Other pages\fNot simulated.\nA simu-\nlation for panel B.", encoding="utf8")
    return dict(target="panel A",
                sources={"paper": dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())},
                checks={
                    "other": dict(scope="context", source="paper", page=2,
                                  text="A simulation for panel B", label="Context only"),
                    "link": dict(scope="target", metric="link", op="==", expect=True, label="Direct link"),
                    "wording": dict(scope="target", source="paper", page=2,
                                    text="Not simulated.", label="Conflicting wording"),
                    "fit": dict(scope="target", metric="error", op="<=", expect=.1, label="Small error")},
                hypotheses={"demo": dict(require=["link", "fit"], context=["other"], caution=["wording"])})


def test_unresolved_pass_fail(plan, tmp_path):
    def run(**kw):
        return defend.assess(plan, kw, tmp_path)["hypotheses"]["demo"]
    assert run(error=.1)["status"] == "unresolved"
    assert run(error=.1, link=False)["status"] == "inconsistent"
    assert run(error=.1, link=True)["status"] == "consistent"
    assert run(error=.10001)["failed"] == ["fit"]
    assert run(error=.1, link=True)["active_cautions"] == ["wording"]
    assert defend.assess(plan, {}, tmp_path)["checks"]["other"]["result"] is True
    plan["hypotheses"]["demo"]["require"] = ["other"]
    with pytest.raises(ValueError, match="context"):
        run()


def test_no_inference_from_missing_text_or_document(plan, tmp_path):
    plan["checks"]["wording"]["text"] = "A verified source for panel A"
    assert defend.assess(plan, {}, tmp_path)["checks"]["wording"]["result"] is None
    plan["sources"]["paper"]["file"] = "absent.pdf"
    assert defend.assess(plan, {}, tmp_path)["checks"]["other"]["result"] is None


def test_literal_passage_cannot_establish_disclosure(plan, tmp_path):
    # "Not simulated." contains this string too.
    plan["checks"]["wording"]["text"] = "simulated."
    plan["hypotheses"]["demo"]["require"] = ["wording"]
    with pytest.raises(ValueError, match="target metrics"):
        defend.assess(plan, {}, tmp_path)


def test_only_triggered_cautions_are_rendered(plan, tmp_path):
    plan["hypotheses"]["demo"]["caution"] = ["wording", "link"]
    plan["sources"]["paper"]["file"] = "absent.pdf"
    assert "[caution]" not in defend.render(defend.assess(plan, {"link": False}, tmp_path))
    assert "[caution]" not in defend.render(defend.assess(plan, {}, tmp_path))
    assert "[caution] Direct link" in defend.render(defend.assess(plan, {"link": True}, tmp_path))


def test_hash_and_path(plan, tmp_path):
    (tmp_path / "methods.txt").write_text("wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        defend.assess(plan, {}, tmp_path)
    plan["sources"]["paper"]["file"] = "../outside"
    with pytest.raises(ValueError, match="outside"):
        defend.assess(plan, {}, tmp_path)


@pytest.mark.parametrize("error", [float("nan"), float("inf"), "0", False])
def test_wrong_values(plan, tmp_path, error):
    with pytest.raises(ValueError):
        defend.assess(plan, {"error": error}, tmp_path)


def test_pdf_pages_and_cli(plan, tmp_path, monkeypatch, capsys):
    file = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 60), "Not simulated.")
        doc.new_page().insert_text((50, 60), "A simulation for panel B")
        doc.save(file)
    plan["sources"]["paper"] = dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["defend", str(path), "--root", str(tmp_path), "--json"])
    defend.main()
    out = json.loads(capsys.readouterr().out)
    assert out["checks"]["other"]["result"] is True
    assert out["checks"]["wording"]["result"] is None
    assert "unresolved" in defend.render(out)
