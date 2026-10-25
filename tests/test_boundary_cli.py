from __future__ import annotations

import argparse

import pytest

from fastedit import boundary_cli


def test_boundary_parser_help_and_defaults(capsys):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    boundary_cli.add_boundary_parser(subparsers)
    args = parser.parse_args(["append", "file.txt", "--content", "text"])
    assert args.timeout == 60
    assert args.max_attempts == 3
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["append", "--help"])
    assert exc.value.code == 0
    assert "--model-path" in capsys.readouterr().out


def test_boundary_missing_model_fails_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(boundary_cli, "_local_model_path", lambda _: (_ for _ in ()).throw(FileNotFoundError("model missing")))
    args = argparse.Namespace(content="payload", model_path=None, cache_dir=None,
                              operation="append", file=str(tmp_path / "x"), timeout=60,
                              max_attempts=3)
    with pytest.raises(SystemExit) as exc:
        boundary_cli.cmd_boundary(args)
    assert exc.value.code == 1
    assert "model missing" in capsys.readouterr().err
