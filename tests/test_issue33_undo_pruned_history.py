"""Issue 33: undo past the 5-step limit names the limit; the last surviving step warns.

The CLI tests run the real CLI with FASTEDIT_BACKUP_DIR pointed at a per-test
directory. The MCP test drives tools_ast.fast_undo through a stand-in for the
server context (the shape test_lang_attributes uses) over the real BackupStore.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from fastedit.mcp.backup import BackupStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, cwd: Path, backup_dir: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    env["FASTEDIT_BACKUP_DIR"] = str(backup_dir)
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=120, env=env, check=False,
        cwd=str(cwd),
    )


def _insert_edits(f: Path, bk: Path, count: int) -> None:
    for i in range(1, count + 1):
        r = run_cli(
            "edit", str(f), "--insert-after", f"l{i}", "--snippet", f"n{i}",
            cwd=f.parent, backup_dir=bk,
        )
        assert r.returncode == 0, r.stderr


def test_issue_reproducer_names_the_limit(tmp_path: Path):
    """7 edits, then undos: undo 5 warns it was the last step, undo 6 names the 5-step limit."""
    f = tmp_path / "u.txt"
    f.write_text("l1\nl2\nl3\nl4\nl5\nl6\nl7\n", encoding="utf-8")
    bk = tmp_path / "bk"
    _insert_edits(f, bk, 7)
    for _ in range(4):
        r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
        assert r.returncode == 0, r.stderr
        assert "last available undo step" not in r.stderr
    r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
    assert r.returncode == 0, r.stderr
    assert "last available undo step" in r.stderr
    assert "2 earlier edit(s) were pruned" in r.stderr
    r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
    assert r.returncode == 1
    assert "is exhausted" in r.stderr and "last 5 edits" in r.stderr
    assert "no undo history" not in r.stderr
    assert f.read_text(encoding="utf-8") == "l1\nn1\nl2\nn2\nl3\nl4\nl5\nl6\nl7\n"


def test_never_edited_file_keeps_the_plain_message(tmp_path: Path):
    """A file with no history and nothing pruned says no undo history, as before."""
    f = tmp_path / "x.txt"
    f.write_text("a\n", encoding="utf-8")
    r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=tmp_path / "bk")
    assert r.returncode == 1
    assert f"no undo history for {f}" in r.stderr


def test_history_within_the_limit_keeps_the_plain_message(tmp_path: Path):
    """3 edits, 4 undos: nothing was pruned, so no undo warns and the 4th keeps the plain message."""
    f = tmp_path / "u.txt"
    original = "l1\nl2\nl3\n"
    f.write_text(original, encoding="utf-8")
    bk = tmp_path / "bk"
    _insert_edits(f, bk, 3)
    for _ in range(3):
        r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
        assert r.returncode == 0, r.stderr
        assert "last available undo step" not in r.stderr
    r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
    assert r.returncode == 1
    assert "no undo history" in r.stderr
    assert f.read_text(encoding="utf-8") == original


def test_store_counts_pruned_steps(tmp_path: Path, monkeypatch):
    """Seven backups under a cap of five leave a pruned count of 2, and pops keep it."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    store = BackupStore()
    key = str(tmp_path / "f.txt")
    assert store.pruned_steps(key) == 0
    for i in range(7):
        store[key] = f"v{i}".encode()
    assert store.pruned_steps(key) == 2
    for _ in range(5):
        store.pop(key)
    assert key not in store
    assert store.pruned_steps(key) == 2


def test_pruned_record_ages_out_after_24_hours(tmp_path: Path, monkeypatch):
    """A pruned-steps record older than 24 h is removed when a store opens."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    store = BackupStore()
    key = str(tmp_path / "f.txt")
    for i in range(6):
        store[key] = f"v{i}".encode()
    assert store.pruned_steps(key) == 1
    old = time.time() - 2 * 86400
    os.utime(store._pruned_path(key), (old, old))
    assert BackupStore().pruned_steps(key) == 0


class _FakeRequestContext:
    def __init__(self, lifespan_context):
        self.lifespan_context = lifespan_context


class _FakeClientContext:
    def __init__(self, lifespan_context):
        self.request_context = _FakeRequestContext(lifespan_context)


class _FakeMcp:
    def __init__(self, lifespan_context):
        self._lifespan_context = lifespan_context

    def get_context(self):
        return _FakeClientContext(self._lifespan_context)


def test_mcp_fast_undo_warns_then_names_the_limit(tmp_path: Path, monkeypatch):
    """MCP fast_undo: the undo that empties a pruned history warns; the next names the limit."""
    from fastedit.mcp import tools_ast

    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    monkeypatch.setenv("FASTEDIT_NO_UPDATE_CHECK", "1")
    store = BackupStore()
    monkeypatch.setattr(
        tools_ast, "mcp", _FakeMcp({"backups": store, "file_locks": defaultdict(asyncio.Lock)}),
    )
    f = tmp_path / "f.txt"
    f.write_bytes(b"v7")
    key = str(f)
    for i in range(7):
        store[key] = f"v{i}".encode()

    async def undo_six_times():
        return [await tools_ast.fast_undo(key) for _ in range(6)]

    results = asyncio.run(undo_six_times())
    assert all("last available undo step" not in r for r in results[:4])
    assert "last available undo step" in results[4]
    assert f.read_bytes() == b"v2"
    assert results[5].startswith(f"Error: undo history for {key} is exhausted")


def test_count_is_not_reset_by_a_later_edit(tmp_path: Path, monkeypatch):
    """After the history runs out, a new edit and its undo still report the earlier pruned steps."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    store = BackupStore()
    key = str(tmp_path / "f.txt")
    for i in range(7):
        store[key] = f"v{i}".encode()
    for _ in range(5):
        store.pop(key)
    store[key] = b"later"
    assert store.pruned_steps(key) == 2
    store.pop(key)
    assert key not in store
    assert store.pruned_steps(key) == 2


def test_damaged_record_is_ignored_and_rewritten(tmp_path: Path, monkeypatch, caplog):
    """A damaged or negative pruned-steps record reads as 0 with a warning; the next prune rewrites it."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    for i, damage in enumerate(("not a number", "-3")):
        store = BackupStore()
        key = str(tmp_path / f"f{i}.txt")
        store._pruned_path(key).write_text(damage, encoding="ascii")
        caplog.clear()
        with caplog.at_level("WARNING", logger="fastedit.backup"):
            assert store.pruned_steps(key) == 0
        assert "damaged undo-history record" in caplog.text
        for j in range(6):
            store[key] = f"v{j}".encode()
        assert store.pruned_steps(key) == 1


def test_mcp_fast_undo_survives_a_damaged_record(tmp_path: Path, monkeypatch):
    """fast_undo reads the record before pop; a damaged one must not stop the restore."""
    from fastedit.mcp import tools_ast

    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    monkeypatch.setenv("FASTEDIT_NO_UPDATE_CHECK", "1")
    store = BackupStore()
    monkeypatch.setattr(
        tools_ast, "mcp", _FakeMcp({"backups": store, "file_locks": defaultdict(asyncio.Lock)}),
    )
    f = tmp_path / "f.txt"
    f.write_bytes(b"new")
    key = str(f)
    store[key] = b"old"
    store._pruned_path(key).write_text("garbage", encoding="ascii")
    result = asyncio.run(tools_ast.fast_undo(key))
    assert result.startswith(f"Reverted {key} to previous state.")
    assert f.read_bytes() == b"old"


def test_mcp_fast_undo_survives_an_unreadable_record(tmp_path: Path, monkeypatch, caplog):
    """An unreadable record (a directory at its path) is logged and read as 0; the undo still restores."""
    from fastedit.mcp import tools_ast

    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    monkeypatch.setenv("FASTEDIT_NO_UPDATE_CHECK", "1")
    store = BackupStore()
    monkeypatch.setattr(
        tools_ast, "mcp", _FakeMcp({"backups": store, "file_locks": defaultdict(asyncio.Lock)}),
    )
    f = tmp_path / "f.txt"
    f.write_bytes(b"new")
    key = str(f)
    store[key] = b"old"
    store._pruned_path(key).mkdir()
    with caplog.at_level("WARNING", logger="fastedit.backup"):
        result = asyncio.run(tools_ast.fast_undo(key))
    assert result.startswith(f"Reverted {key} to previous state.")
    assert f.read_bytes() == b"old"
    assert key not in store
    assert "unreadable undo-history record" in caplog.text


def test_save_past_the_cap_survives_an_unwritable_record(tmp_path: Path, monkeypatch, caplog):
    """A record that cannot be written is logged; the save whose prune tried to write it still succeeds."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    store = BackupStore()
    key = str(tmp_path / "f.txt")
    store._pruned_path(key).mkdir()
    with caplog.at_level("WARNING", logger="fastedit.backup"):
        for i in range(6):
            store[key] = f"v{i}".encode()
    assert len(store._key_paths(key)) == 5
    assert "could not record pruned undo steps" in caplog.text
    assert store.pruned_steps(key) == 0


def test_store_opens_with_an_unremovable_stale_record(tmp_path: Path, monkeypatch, caplog):
    """A stale record that cannot be removed is logged; opening the store does not fail."""
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(tmp_path / "bk"))
    record = BackupStore()._pruned_path(str(tmp_path / "f.txt"))
    record.mkdir()
    old = time.time() - 2 * 86400
    os.utime(record, (old, old))
    with caplog.at_level("WARNING", logger="fastedit.backup"):
        BackupStore()
    assert "could not remove a stale undo-history record" in caplog.text
    assert record.is_dir()


def test_cli_undo_survives_an_unreadable_record(tmp_path: Path, monkeypatch):
    """The CLI undo restores the file when the record is unreadable (a directory at its path)."""
    f = tmp_path / "u.txt"
    f.write_text("l1\n", encoding="utf-8")
    bk = tmp_path / "bk"
    monkeypatch.setenv("FASTEDIT_BACKUP_DIR", str(bk))
    BackupStore()._pruned_path(str(f)).mkdir()
    _insert_edits(f, bk, 1)
    r = run_cli("undo", str(f), cwd=tmp_path, backup_dir=bk)
    assert r.returncode == 0, r.stderr
    assert f.read_text(encoding="utf-8") == "l1\n"
