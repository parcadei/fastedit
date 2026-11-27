"""Issue 39: move-to-file drops or narrows the import of the moved symbol in the destination.

The destination used to keep importing a name it now defines (a duplicate binding,
exit 0), and an emptied source file passed without a word. The CLI tests run the
real CLI in a project with a .git marker so tldr scopes its search, the setup
test_fast_move_to_file uses; the planner tests call _plan_destination_imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LIB_TS = "export function betaFn(x: number): number {\n  return x * 2;\n}\n"
GAMMA_TS = "\nexport function gammaFn(): number {\n  return 3;\n}\n"


def run_cli(*args: str, cwd: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=180, env=env, check=False,
        cwd=str(cwd),
    )


def make_ts_project(tmp_path: Path, app_import: str, lib_extra: str = "") -> Path:
    """The issue reproducer layout: src/lib.ts, src/app.ts and src/consumer.ts."""
    (tmp_path / ".git").mkdir()
    src = tmp_path / "src"
    src.mkdir()
    (src / "lib.ts").write_text(LIB_TS + lib_extra, encoding="utf-8")
    (src / "app.ts").write_text(
        app_import + "export function fn1(): number { return betaFn(1); }\n",
        encoding="utf-8",
    )
    (src / "consumer.ts").write_text(
        "import { betaFn } from \"./lib\";\nexport const c = betaFn(1);\n", encoding="utf-8",
    )
    return src


def move_beta(tmp_path: Path, *extra: str):
    return run_cli("move-to-file", "betaFn", "src/lib.ts", "src/app.ts", *extra, cwd=tmp_path)


def test_issue_reproducer_drops_the_destination_import(tmp_path: Path):
    """The destination stops importing the moved symbol; consumers import it from the destination."""
    src = make_ts_project(tmp_path, "import { betaFn } from \"./lib\";\n")
    r = move_beta(tmp_path)
    assert r.returncode == 0, r.stderr
    app = (src / "app.ts").read_text(encoding="utf-8")
    assert "from \"./lib\"" not in app
    assert app.count("function betaFn") == 1
    assert app.startswith("export function fn1")
    assert "from \"./app\"" in (src / "consumer.ts").read_text(encoding="utf-8")
    assert "line removed" in r.stdout


def test_emptied_source_warns_on_stderr(tmp_path: Path):
    """Moving the only symbol out of a file warns that the file is left empty."""
    src = make_ts_project(tmp_path, "import { betaFn } from \"./lib\";\n")
    r = move_beta(tmp_path)
    assert r.returncode == 0, r.stderr
    assert (src / "lib.ts").read_text(encoding="utf-8").strip() == ""
    assert "is left empty by this move" in r.stderr


def test_multi_name_destination_import_keeps_the_other_names(tmp_path: Path):
    """An import of several names drops only the moved one; a non-empty source gives no warning."""
    src = make_ts_project(
        tmp_path, "import { betaFn, gammaFn } from \"./lib\";\n", lib_extra=GAMMA_TS,
    )
    r = move_beta(tmp_path)
    assert r.returncode == 0, r.stderr
    app = (src / "app.ts").read_text(encoding="utf-8")
    assert app.startswith("import { gammaFn } from \"./lib\";\n")
    assert app.count("function betaFn") == 1
    assert "left empty" not in r.stderr


def test_aliased_destination_import_is_left_for_review(tmp_path: Path):
    """An aliased import of the moved symbol stays unchanged and is reported for manual review."""
    src = make_ts_project(tmp_path, "import { betaFn as b } from \"./lib\";\n")
    r = move_beta(tmp_path)
    assert r.returncode == 0, r.stderr
    app = (src / "app.ts").read_text(encoding="utf-8")
    assert app.startswith("import { betaFn as b } from \"./lib\";\n")
    assert "[manual review]" in r.stdout


def test_dry_run_writes_nothing_and_shows_the_removal(tmp_path: Path):
    """--dry-run leaves every file unchanged and lists the destination line it would remove."""
    src = make_ts_project(tmp_path, "import { betaFn } from \"./lib\";\n")
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    r = move_beta(tmp_path, "--dry-run")
    assert r.returncode == 0, r.stderr
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
    assert "line removed" in r.stdout


def test_python_import_below_the_after_anchor_is_dropped(tmp_path: Path):
    """An import that sits below the --after anchor is still found and dropped."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "a.py").write_text(
        "def foo():\n    return 1\n\n\ndef other():\n    return 2\n", encoding="utf-8",
    )
    (tmp_path / "b.py").write_text(
        "def first():\n    return 1\n\n\nfrom a import foo\n\n\ndef last():\n    return foo()\n",
        encoding="utf-8",
    )
    r = run_cli("move-to-file", "foo", "a.py", "b.py", "--after", "first", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    b = (tmp_path / "b.py").read_text(encoding="utf-8")
    assert "from a import foo" not in b
    assert b.count("def foo") == 1
    assert b.index("def first") < b.index("def foo") < b.index("def last")


def test_file_named_family_keeps_the_destination_require(tmp_path: Path):
    """Ruby imports name the source file; the destination keeps its require_relative line."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "lib.rb").write_text(
        "def beta_fn\n  2\nend\n\ndef gamma_fn\n  3\nend\n", encoding="utf-8",
    )
    (tmp_path / "app.rb").write_text(
        "require_relative \"lib\"\n\ndef fn1\n  gamma_fn\nend\n", encoding="utf-8",
    )
    r = run_cli("move-to-file", "beta_fn", "lib.rb", "app.rb", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    app = (tmp_path / "app.rb").read_text(encoding="utf-8")
    assert app.startswith("require_relative \"lib\"\n")
    assert app.count("def beta_fn") == 1


def plan_for(tmp_path: Path, name: str, text: str, family: str, symbol: str, specifier: str):
    """Run the destination planner on a one-file destination whose line 1 is the import."""
    from fastedit.inference.move_to_file import _plan_destination_imports

    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return _plan_destination_imports(
        family=family, symbol=symbol, to_path=path, dest_refs=[{"line": 1}], specifier=specifier,
    )


def test_planner_keeps_a_rust_glob_import(tmp_path: Path):
    """A Rust glob import of the source module stays as it is and is not reported."""
    overrides, rewrites = plan_for(tmp_path, "app.rs", "use crate::lib::*;\n", "rust", "Bar", "crate::app")
    assert overrides == {}
    assert rewrites == []


def test_planner_narrows_a_rust_braced_use(tmp_path: Path):
    """A Rust braced use drops only the moved name."""
    overrides, rewrites = plan_for(
        tmp_path, "app.rs", "use crate::lib::{Bar, Baz};\n", "rust", "Bar", "crate::app",
    )
    assert overrides == {0: "use crate::lib::Baz;\n"}
    assert [r.split for r in rewrites] == [True]


def test_planner_drops_a_java_single_type_import(tmp_path: Path):
    """A Java import of the moved type is dropped."""
    overrides, rewrites = plan_for(tmp_path, "App.java", "import pkg.lib.Bar;\n", "java", "Bar", "pkg.app")
    assert overrides == {0: ""}
    assert [r.new_import for r in rewrites] == [""]


def test_planner_sends_module_import_families_to_review(tmp_path: Path):
    """Swift and Elixir destination imports name modules: unchanged, reported for manual review."""
    for name, text, family in (("app.swift", "import Lib\n", "swift"), ("app.ex", "alias Lib.Bar\n", "elixir")):
        overrides, rewrites = plan_for(tmp_path, name, text, family, "Bar", "Lib")
        assert overrides == {}
        assert [r.manual_review for r in rewrites] == [True]


def test_planner_keeps_crlf_on_a_narrowed_import(tmp_path: Path):
    """In a CRLF destination the narrowed import keeps CRLF, and a Rust glob line stays untouched."""
    overrides, _ = plan_for(
        tmp_path, "app.ts", "import { betaFn, gammaFn } from \"./lib\";\r\n", "ts", "betaFn", "./app",
    )
    assert overrides == {0: "import { gammaFn } from \"./lib\";\r\n"}
    overrides, rewrites = plan_for(tmp_path, "app.rs", "use crate::lib::*;\r\n", "rust", "Bar", "crate::app")
    assert overrides == {}
    assert rewrites == []


def test_planner_sends_a_spaced_alias_to_review(tmp_path: Path):
    """An alias written with extra spaces is still an alias: unchanged, reported for manual review."""
    overrides, rewrites = plan_for(
        tmp_path, "app.ts", "import { betaFn  as b } from \"./lib\";\n", "ts", "betaFn", "./app",
    )
    assert overrides == {}
    assert [r.manual_review for r in rewrites] == [True]


def test_python_import_above_the_after_anchor_is_dropped(tmp_path: Path):
    """An import above the --after anchor is dropped and the symbol lands after the anchor."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "a.py").write_text(
        "def foo():\n    return 1\n\n\ndef other():\n    return 2\n", encoding="utf-8",
    )
    (tmp_path / "b.py").write_text(
        "from a import foo\n\n\ndef first():\n    return foo()\n\n\ndef last():\n    return 2\n",
        encoding="utf-8",
    )
    r = run_cli("move-to-file", "foo", "a.py", "b.py", "--after", "first", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    b = (tmp_path / "b.py").read_text(encoding="utf-8")
    assert "from a import foo" not in b
    assert b.count("def foo") == 1
    assert b.index("def first") < b.index("def foo") < b.index("def last")
