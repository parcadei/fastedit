from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.llm
@pytest.mark.parametrize(
    ("operation", "filename", "original", "content", "flag", "expected"),
    [
        (
            "append",
            "data.json",
            b'{\n  "name": "Ada"\n}\n',
            '"active": true',
            "--as-last-member",
            b'{\n  "name": "Ada",\n  "active": true\n}\n',
        ),
        (
            "append",
            "items.json",
            b'[\n  "apple"\n]\n',
            '"pear"',
            "--as-last-member",
            b'[\n  "apple",\n  "pear"\n]\n',
        ),
        (
            "append",
            "script.py",
            b'def main():\n    print("hello")\n\nif __name__ == "__main__":\n    main()\n',
            'def helper():\n    return "ready"',
            "--as-last-member",
            b'def main():\n    print("hello")\n\ndef helper():\n    return "ready"\n\nif __name__ == "__main__":\n    main()\n',
        ),
        (
            "prepend",
            "script.py",
            b'#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nprint("ready")\n',
            '"""Module documentation."""',
            "--after-prologue",
            b'#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n"""Module documentation."""\nprint("ready")\n',
        ),
    ],
)
def test_boundary_structural_cli(
    tmp_path: Path,
    operation: str,
    filename: str,
    original: bytes,
    content: str,
    flag: str,
    expected: bytes,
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
            flag,
            "--cache-dir",
            str(tmp_path / "model-cache"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == expected
