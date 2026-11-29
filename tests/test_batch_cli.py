import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from fastedit import batch_cli


def test_apply_runs_batch_once_with_job_root(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "job.json").write_text(json.dumps({"version": 1, "root": str(root)}))
    calls = []
    monkeypatch.setattr("fastedit.batch_execute.run_batch", lambda plan, actual_root, resume=False: calls.append((plan, actual_root, resume)) or {})

    batch_cli.cmd_job(SimpleNamespace(job_command="apply", job_dir=str(tmp_path)))

    assert calls == [(tmp_path / "plan.jsonl", root, False)]
    assert capsys.readouterr().out.strip() == "{}"


def test_plan_streams_entries(tmp_path, monkeypatch, capsys):
    manifest = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr("fastedit.batch_manifest.load_manifest", lambda path: manifest)
    monkeypatch.setattr("fastedit.batch_plan.create_plan", lambda value, out, boundary_generator=None: tmp_path / "plan.jsonl")

    class Entries:
        def __iter__(self):
            yield {"status": "planned"}
            yield {"status": "refused"}

    monkeypatch.setattr("fastedit.batch_plan.read_plan", lambda plan, root: Entries())
    with __import__("pytest").raises(SystemExit) as exc:
        batch_cli.cmd_job(SimpleNamespace(
            job_command="plan",
            manifest="manifest",
            job_dir=str(tmp_path),
        ))
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"plan": str(tmp_path / "plan.jsonl"), "planned": 1, "refused": 1}


def test_job_cli_1000_file_lifecycle_is_hermetic(tmp_path):

    root = tmp_path / "tree"
    root.mkdir()
    originals = {}
    for index in range(1000):
        path = root / f"file-{index:04}.txt"
        content = f"file {index:04}: before\n".encode()
        path.write_bytes(content)
        originals[path] = content

    manifest = tmp_path / "operations.json"
    manifest.write_text(json.dumps({
        "version": 1,
        "root": str(root),
        "include": ["*.txt"],
        "exclude": [],
        "operations": [{"kind": "literal_replace", "old": "before", "new": "after", "expected_count": 1}],
    }))
    job_dir = tmp_path / "job"
    env = os.environ.copy()
    env.update({
        "FASTEDIT_BACKUP_DIR": str(tmp_path / "backups"),
        "FASTEDIT_LOCK_DIR": str(tmp_path / "locks"),
        "FASTEDIT_HUB_DIR": str(tmp_path / "hub"),
        "FASTEDIT_NO_UPDATE_CHECK": "1",
        "HOME": str(tmp_path / "home"),
    })

    def run(*args, expected=0):
        result = subprocess.run(
            [sys.executable, "-m", "fastedit", "job", *map(str, args)],
            cwd=Path(__file__).resolve().parents[1], env=env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        if expected:
            return result
        return json.loads(result.stdout.strip().splitlines()[-1])

    plan = run("plan", manifest, "--out", job_dir)
    assert plan["planned"] == 1000 and plan["refused"] == 0
    assert all(path.read_bytes() == original for path, original in originals.items())

    applied = run("apply", job_dir)
    assert applied.get("applied") == 1000
    goldens = {path: original.replace(b"before", b"after") for path, original in originals.items()}
    assert all(path.read_bytes() == golden for path, golden in goldens.items())

    resumed = run("resume", job_dir)
    assert resumed.get("applied", 0) == 0
    assert all(path.read_bytes() == golden for path, golden in goldens.items())

    rolled_back = run("rollback", job_dir)
    assert rolled_back.get("rolled_back") == 1000
    assert all(path.read_bytes() == original for path, original in originals.items())

    stale = run("apply", job_dir, expected=1)
    assert "Error:" in stale.stderr
    assert "journal exists; use resume=True" in stale.stderr
    assert "Traceback" not in stale.stderr
    assert all(path.read_bytes() == original for path, original in originals.items())


def test_job_plan_has_no_model_options():
    """`fastedit job plan` plans append/prepend hermetically, so it offers no model options."""
    result = subprocess.run(
        [sys.executable, "-m", "fastedit", "job", "plan", "--help"],
        capture_output=True, text=True, timeout=60, check=False,
        env={**os.environ, "FASTEDIT_NO_UPDATE_CHECK": "1"},
    )
    assert result.returncode == 0, result.stderr
    for gone in ("--model-path", "--cache-dir", "--model-timeout", "--max-model-calls"):
        assert gone not in result.stdout
