"""Without a usable CUDA device the CLI warns and runs on the CPU instead of exiting."""

from types import SimpleNamespace

import pytest

from rngdetect import cli
from rngdetect.match import gpu


@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(gpu, "available", lambda: False)


def test_corpus_run_falls_back_to_cpu(no_cuda, capsys):
    a = SimpleNamespace(cpu=False)
    seen = {}
    tot = cli._corpus_run(a, lambda: seen.setdefault("gpu", not a.cpu) or {"shards": 0})
    assert seen["gpu"] is False and a.cpu is True and tot == {"shards": 0}
    err = capsys.readouterr().err
    assert "no CUDA device" in err and "no coarse scan" in err
    assert "\033[33m" not in err          # captured stderr is not a terminal: no colour codes


def test_corpus_run_cpu_flag_gives_no_warning(no_cuda, capsys):
    a = SimpleNamespace(cpu=True)
    cli._corpus_run(a, lambda: {})
    assert capsys.readouterr().err == ""


def test_warning_is_yellow_on_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True, raising=False)
    cli._warn("careful")
    assert capsys.readouterr().err == "\033[33mcareful\033[0m\n"


def test_screen_gpu_flag_falls_back(no_cuda, monkeypatch, capsys, tmp_path):
    import rngdetect.screen as screen
    calls = []
    monkeypatch.setattr(screen, "screen_file", lambda p, index, deep, use_gpu, matchers, raster: calls.append(use_gpu) or {})
    monkeypatch.setattr(cli, "_brief", lambda res: "")
    a = SimpleNamespace(gpu=True, matchers="auto", out=None, margin_bits=None, inputs=[tmp_path / "x.csv"],
                        index=None, deep=False, verbose=False, raster=False)
    cli.cmd_screen(a)
    assert calls == [False] and a.matchers == "ordered,sorted,trend,column-pairs"
    assert "--gpu ignored" in capsys.readouterr().err
