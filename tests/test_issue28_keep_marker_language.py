"""Issue 28: a keep-marker quoted in Markdown inline code is content; every other scan is unchanged.

markers.INLINE_SPAN_DELIMITERS declares inline-span delimiters per language (the
Markdown backtick). A span opened and closed on one line is blanked before the
mid-line comment scan; every comment opener stays active in every language.
Marker strings are built from parts so this file never holds a marker line that
fastedit itself would parse.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from fastedit.data_gen.ast_analyzer import EXTENSION_TO_LANGUAGE
from fastedit.inference.markers import INLINE_SPAN_DELIMITERS, mask_inline_spans
from fastedit.inference.text_match import snippet_has_keep_marker

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TAIL = "... existing " + "code ..."
SLASH = "// " + TAIL
HASH = "# " + TAIL


def run_cli(*args: str, cwd: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=120, env=env, check=False,
        cwd=str(cwd),
    )


def md(*lines: str) -> str:
    """A Markdown section snippet with the given body lines."""
    return "## Note\n\n" + "\n".join(lines) + "\n"


def test_span_delimiters_are_keyed_by_detected_language_names():
    """Every INLINE_SPAN_DELIMITERS key is a name detect_language can return."""
    assert set(INLINE_SPAN_DELIMITERS) <= set(EXTENSION_TO_LANGUAGE.values())


def test_mask_blanks_paired_spans_and_keeps_positions():
    """Paired spans become spaces of the same width; an unpaired delimiter stays."""
    assert mask_inline_spans("a `b` c", "markdown") == "a     c"
    assert mask_inline_spans("a `b", "markdown") == "a `b"
    assert mask_inline_spans("a `b` c", None) == "a `b` c"
    assert mask_inline_spans("a `b` c", "python") == "a `b` c"


@pytest.mark.parametrize("marker", [SLASH, HASH])
def test_markdown_inline_code_mention_is_content(marker: str):
    """Prose quoting a marker in inline code is content, for both openers."""
    snippet = md(f"Write `{marker}` in snippets. new.")
    assert snippet_has_keep_marker(snippet, None, "markdown") is False


@pytest.mark.parametrize("prefix", ["See #28 for", "See https://example.com for"])
def test_markdown_opener_before_the_span_does_not_refuse(prefix: str):
    """A # or a URL before a quoted marker is not a comment carrying it."""
    snippet = md(f"{prefix} `{SLASH}` usage.")
    assert snippet_has_keep_marker(snippet, None, "markdown") is False


def test_markdown_heading_quoting_a_marker_is_content():
    """A heading that quotes a marker in inline code is content."""
    snippet = f"## Using `{SLASH}`\n\nText.\n"
    assert snippet_has_keep_marker(snippet, None, "markdown") is False


@pytest.mark.parametrize("body", [
    ("```js", "function f() {", f"  const x = 1;  {SLASH}", "}", "```"),
    ("```python", "def f():", f"    x = 1  {HASH}", "```"),
])
def test_markdown_fenced_marker_after_code_still_refuses(body: tuple[str, ...]):
    """A fenced code line with a marker after code refuses, as it does with no language."""
    snippet = md(*body)
    assert snippet_has_keep_marker(snippet, None, "markdown") is True
    assert snippet_has_keep_marker(snippet) is True


def test_markdown_unpaired_backtick_does_not_hide_a_marker():
    """An unpaired backtick before a real marker leaves the marker scanned: refuses."""
    snippet = md(f"Press the ` key  {SLASH}")
    assert snippet_has_keep_marker(snippet, None, "markdown") is True


def test_markdown_span_ending_in_backslash_does_not_hide_a_later_marker():
    """A span ending in a backslash closes at its backtick; a later marker refuses."""
    snippet = md(f"Use `a\\` here  {SLASH}")
    assert snippet_has_keep_marker(snippet, None, "markdown") is True


def test_markdown_bare_prose_mention_still_refuses():
    """Accepted loud limit: a marker mentioned in prose without backticks refuses."""
    snippet = md(f"Write {SLASH} in snippets.")
    assert snippet_has_keep_marker(snippet, None, "markdown") is True


def test_markdown_whole_line_marker_still_refuses():
    """A whole-line marker is a directive in Markdown too, slash and HTML forms alike."""
    assert snippet_has_keep_marker(md(SLASH), None, "markdown") is True
    assert snippet_has_keep_marker(md("<!-- " + TAIL + " -->"), None, "markdown") is True


def test_code_marker_after_code_still_refuses():
    """Mid-line markers after code still refuse in Python and JavaScript snippets."""
    assert snippet_has_keep_marker(f"def f():\n    x = 1  {HASH}\n", None, "python") is True
    js = f"function f() {{\n  const x = 1;  {SLASH}\n}}\n"
    assert snippet_has_keep_marker(js, None, "javascript") is True


SAMPLE_LINES = [
    f"x = 1  {HASH}",
    f"x = 1;  {SLASH}",
    f"s = `{SLASH}`",
    f"s = \"{SLASH}\"",
    f"q = a // b  {HASH}",
    f"t = `a` + 1  {SLASH}",
    "plain line",
]


@pytest.mark.parametrize(
    "language", sorted(set(EXTENSION_TO_LANGUAGE.values()) - set(INLINE_SPAN_DELIMITERS)),
)
def test_other_languages_match_the_no_language_verdict(language: str):
    """A language with no span delimiters decides every sample line exactly as no language does."""
    for line in SAMPLE_LINES:
        snippet = f"{line}\n"
        assert snippet_has_keep_marker(snippet, None, language) == snippet_has_keep_marker(snippet)


def test_issue_reproducer_replaces_the_markdown_section(tmp_path: Path):
    """The issue reproducer: --replace Note applies and the line ends in new."""
    f = tmp_path / "k.md"
    prose = "Write the placeholder as `" + SLASH + "` in snippets."
    f.write_text(f"# K\n\n## Note\n\n{prose} old.\n", encoding="utf-8")
    r = run_cli(
        "edit", str(f), "--replace", "Note", "--snippet", f"## Note\n\n{prose} new.",
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_text(encoding="utf-8") == f"# K\n\n## Note\n\n{prose} new.\n"
