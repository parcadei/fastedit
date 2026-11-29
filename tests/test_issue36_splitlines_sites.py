"""Every line split of file or snippet text uses fastedit's line model (TRDD-BSP35SC4).

str.splitlines() also ends a line at U+2028, U+2029, U+0085, VT, FF and FS-RS, so a
view built with it drifts from grep, tldr and tree-sitter rows (issue 36). File and
snippet text is split with split_join.split_lines / split_lines_keepends. The calls
in ALLOWED split journals, lock or slot files, subprocess output or bytes, whose
lines are never file lines.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from fastedit.cli import main

SRC = Path(__file__).resolve().parents[1] / "src" / "fastedit"

ALLOWED = {
    ("batch_execute.py", "run_batch", "journal.read_text()"),
    ("batch_recovery.py", "_events", "journal.read_text()"),
    ("file_lock.py", "_read_holder", 'raw.decode("utf-8", errors="replace")'),
    ("resource_hub.py", "_read_slot_pids", 'raw.decode("utf-8", errors="replace")'),
    (
        "data_gen/ast_analyzer.py",
        "bounded_parse_diagnostics",
        '(proc.stderr or "").strip()',
    ),
    ("inference/append_plan.py", "_prologue_end", "raw[start:]"),
    ("inference/append_plan.py", "_build_plan", "raw"),
    ("split_join.py", "join_csv_chunks", "chunks[0]"),
    ("split_join.py", "join_csv_chunks", "chunk"),
    ("cli.py", "_skills_output_tail", 'stream or ""'),
}


def _splitlines_calls() -> list[tuple[str, str, str, int]]:
    found: list[tuple[str, str, str, int]] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        source = path.read_text(encoding="utf-8")

        def visit(node, names, source=source, rel=rel):
            for child in ast.iter_child_nodes(node):
                inner = names
                if isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    inner = [*names, child.name]
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "splitlines"
                ):
                    receiver = ast.get_source_segment(source, child.func.value) or ""
                    found.append(
                        (rel, ".".join(names) or "<module>", receiver, child.lineno)
                    )
                visit(child, inner)

        visit(ast.parse(source), [])
    return found


def test_no_raw_splitlines_on_file_or_snippet_text():
    """Only journals, lock and slot files, subprocess output and bytes use .splitlines()."""
    unexpected = [call for call in _splitlines_calls() if call[:3] not in ALLOWED]
    assert not unexpected, (
        "use split_join.split_lines or split_lines_keepends: "
        + ", ".join(f"{rel}:{line} in {where}" for rel, where, _, line in unexpected)
    )


def test_allowlist_has_no_stale_entries():
    """Every allowlisted call still exists, so the list cannot hide a moved site."""
    present = {call[:3] for call in _splitlines_calls()}
    assert ALLOWED <= present, sorted(ALLOWED - present)


def test_replace_keeps_a_u2028_string_on_the_deterministic_path(
    tmp_path, monkeypatch, capsys
):
    """A U+2028 inside a string is no line end, so --replace stays deterministic."""
    target = tmp_path / "a.py"
    target.write_text(
        'def f():\n    s = "x y"\n    return s\n\n\ndef g():\n    return 2\n',
        encoding="utf-8",
    )
    snippet = tmp_path / "snip.py"
    snippet.write_text(
        'def f():\n    s = "x y"\n    t = 1\n    return s\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fastedit", "edit", str(target), "--replace", "f", "--snippet", f"@{snippet}"],
    )
    code = 0
    try:
        main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    err = capsys.readouterr().err
    assert code == 0, err
    assert target.read_text(encoding="utf-8") == (
        'def f():\n    s = "x y"\n    t = 1\n    return s\n\n\ndef g():\n    return 2\n'
    )
    assert "content-faithfulness" not in err, err
    assert "model path" not in err, err
