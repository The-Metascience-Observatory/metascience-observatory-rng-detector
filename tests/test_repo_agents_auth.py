"""run_repo_agents.claude: Anthropic API key first, Claude Code subscription once the API is out of
credits. A fake `claude` on PATH reports which billing it saw; nothing reaches Anthropic."""

import importlib.util
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
FAKE = """#!/bin/sh
cat > /dev/null
if [ -n "$ANTHROPIC_API_KEY" ]; then
  echo "billing=api key=$ANTHROPIC_API_KEY"
  if [ "$ANTHROPIC_API_KEY" = "sk-broke" ]; then
    echo 'API Error: 400 {"error":{"message":"Your credit balance is too low to access the Anthropic API."}}'
    exit 1
  fi
else
  echo "billing=subscription"
fi
"""


@pytest.fixture
def D(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_repo_agents_t", HERE / "scripts" / "run_repo_agents.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "claude").write_text(FAKE)
    (bin_ / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(mod, "OUT", tmp_path / "out")
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(mod, "API_KEY_FILE", tmp_path / "anthropic.env")
    return mod


def _run(D, tmp_path, name="t"):
    log = tmp_path / "out" / f"{name}.log"
    rc, _ = D.claude("hi", [], "sonnet", 60, log)
    return rc, log.read_text()


def test_api_key_used_by_default(D, tmp_path):
    (tmp_path / "anthropic.env").write_text('ANTHROPIC_API_KEY="sk-good"\n')
    rc, out = _run(D, tmp_path)
    assert rc == 0 and "billing=api key=sk-good" in out and "via Anthropic API" in out
    assert not D.API_OUT.is_set()


def test_out_of_credits_falls_back_to_subscription(D, tmp_path):
    (tmp_path / "anthropic.env").write_text("ANTHROPIC_API_KEY=sk-broke\n")
    rc, out = _run(D, tmp_path, "a")
    assert rc == 0 and "credit balance is too low" in out and out.rstrip().endswith("billing=subscription")
    assert D.API_OUT.is_set()
    rc, out = _run(D, tmp_path, "b")                  # later runs skip the API
    assert rc == 0 and "billing=api" not in out and "billing=subscription" in out


def test_no_key_or_subscription_mode(D, tmp_path, monkeypatch):
    rc, out = _run(D, tmp_path, "a")                  # no key file: subscription
    assert "billing=subscription" in out
    (tmp_path / "anthropic.env").write_text("ANTHROPIC_API_KEY=sk-good\n")
    D.API_OUT.clear()
    monkeypatch.setitem(D.AUTH, "mode", "subscription")
    rc, out = _run(D, tmp_path, "b")
    assert "billing=subscription" in out and "sk-good" not in out


def test_paper_failure_does_not_switch(D, tmp_path):
    assert not D.api_unusable("Error: replay failed on table 2")
    assert D.api_unusable("Your credit balance is too low to access the Anthropic API.")
