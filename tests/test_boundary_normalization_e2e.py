from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.llm
@pytest.mark.parametrize(
    ("operation", "filename", "original", "content", "expected"),
    [
        ("append", "notes.txt", b"old trailing  \n", "new trailing  ", b"old trailing  \nnew trailing\n"),
        ("append", "notes.md", b"  - one\n", "- two  ", b"  - one\n  - two\n"),
        ("prepend", "notes.txt", b"body\n", "intro  ", b"intro\nbody\n"),
    ],
)
def test_boundary_cli_normalizes_model_output(
    tmp_path: Path, operation: str, filename: str, original: bytes, content: str, expected: bytes
) -> None:
    target = tmp_path / filename
    target.write_bytes(original)
    env = os.environ.copy()
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(tmp_path)
    env["HF_HOME"] = str(tmp_path / "hf")
    env["FASTEDIT_HUB_DIR"] = str(tmp_path / "hub")
    env["FASTEDIT_BACKUP_DIR"] = str(tmp_path / "backups")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fastedit",
            operation,
            str(target),
            "--content",
            content,
            "--cache-dir",
            str(tmp_path / "model-cache"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == expected
