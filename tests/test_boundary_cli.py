from __future__ import annotations

import argparse

import pytest

from fastedit import boundary_cli


def _parser():
    parser = argparse.ArgumentParser()
    boundary_cli.add_boundary_parser(parser.add_subparsers())
    return parser


def test_boundary_parser_help_and_options(capsys):
    parser = _parser()
    args = parser.parse_args(["append", "file.txt", "--content", "text"])
    assert args.operation == "append" and args.content == "text"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["append", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--as-last-member" in out
    for gone in ("--model-path", "--cache-dir", "--timeout", "--max-attempts"):
        assert gone not in out


@pytest.mark.parametrize("gone", ["--model-path", "--cache-dir", "--timeout", "--max-attempts"])
def test_boundary_parser_rejects_removed_model_options(gone, capsys):
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["append", "file.txt", "--content", "text", gone, "1"])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_boundary_missing_file_fails_cleanly(tmp_path, capsys):
    args = argparse.Namespace(content="payload", operation="append", file=str(tmp_path / "missing.txt"))
    with pytest.raises(SystemExit) as exc:
        boundary_cli.cmd_boundary(args)
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("Error: ")
