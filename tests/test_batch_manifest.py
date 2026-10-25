import subprocess

import pytest

from fastedit.batch_manifest import iter_files, load_manifest


def manifest(root, **overrides):
    data = {"version": 1, "root": str(root), "include": ["**/*.txt", "*.txt"],
            "exclude": [], "operations": [{"kind": "literal_replace", "old": "a", "new": "b", "expected_count": 1}]}
    data.update(overrides)
    return data


def test_valid_and_stable_fingerprint(tmp_path):
    job = load_manifest(manifest(tmp_path))
    assert job.fingerprint == load_manifest(manifest(tmp_path)).fingerprint
    assert len(job.fingerprint) == 64


@pytest.mark.parametrize("changes", [
    {"version": 2}, {"extra": True}, {"include": []},
    {"operations": [{"kind": "literal_replace", "old": "", "new": "b", "expected_count": 1}]},
    {"operations": [{"kind": "append", "content": "x", "surprise": 1}]},
    {"operations": [{"kind": "delete_block", "old": "x", "expected_count": 0}]},
])
def test_invalid_manifest(tmp_path, changes):
    with pytest.raises(ValueError):
        load_manifest(manifest(tmp_path, **changes))


def test_valid_rename_symbol_schema(tmp_path):
    operation = {"kind": "rename_symbol", "definition_file": "src/module.py", "symbol": "old_name",
                 "new_name": "new_name", "expected_total": 2}
    job = load_manifest(manifest(tmp_path, operations=[operation]))
    assert job.operations == (operation,)


@pytest.mark.parametrize("changes", [
    {"definition_file": ""}, {"definition_file": "/absolute.py"},
    {"definition_file": "../outside.py"}, {"definition_file": "src/../outside.py"},
    {"symbol": ""}, {"symbol": 1}, {"new_name": ""}, {"new_name": None},
    {"expected_total": 0}, {"expected_total": -1}, {"expected_total": True},
    {"expected_total": 1.5},
])
def test_invalid_rename_symbol_schema(tmp_path, changes):
    operation = {"kind": "rename_symbol", "definition_file": "src/module.py", "symbol": "old_name",
                 "new_name": "new_name", "expected_total": 2}
    operation.update(changes)
    with pytest.raises(ValueError):
        load_manifest(manifest(tmp_path, operations=[operation]))


def test_root_is_resolved(tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside.txt")
    outside.write_text("ok")
    try:
        job = load_manifest(manifest(tmp_path))
        outside.unlink()
        assert all(p.resolve().is_relative_to(job.root) for p in iter_files(job))
    finally:
        outside.unlink(missing_ok=True)


def test_stream_discovery_filters_links_ignored_binary_and_hardlinks(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, timeout=10)
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "keep.txt").write_text("text\x01 ok")
    (tmp_path / "ignored.txt").write_text("no")
    (tmp_path / "binary.txt").write_bytes(b"text\0binary")
    (tmp_path / "zalias.txt").hardlink_to(tmp_path / "keep.txt")
    (tmp_path / "link.txt").symlink_to(tmp_path / "keep.txt")
    for i in range(1000):
        (tmp_path / f"f{i}.txt").write_text("x")
    files = list(iter_files(load_manifest(manifest(tmp_path))))
    assert len(files) == 1001  # keep + 1000 generated; hardlink is deduplicated
    assert not any(p.name in {"ignored.txt", "binary.txt", "link.txt", "zalias.txt"} for p in files)
