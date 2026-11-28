"""Issue 40: a body-less Python header at the end of the file is ONE trait.

_colon_suite_opener_violations used to flag such a header on ENDMARKER and
again after the token loop. merged_is_acceptable matches error traits as a
multiset, so a merge that only moved the header to the end of the file was
judged to add a parse error and the model-merge battery rejected it.
"""

from fastedit.data_gen.ast_analyzer import parse_diagnostics
from fastedit.inference.chunked_merge import merged_is_acceptable

MID_FILE = "def f():\n    pass\nif x:\ny = 1\n"
END_OF_FILE = "def f():\n    pass\nif x:\n"
COLON = (22, 23, "INDENT")


def test_end_of_file_header_is_one_trait():
    """A body-less header as the last statement yields exactly one INDENT trait."""
    assert parse_diagnostics(END_OF_FILE, "python").errors == [COLON]


def test_mid_file_header_is_one_trait():
    """A body-less header followed by a peer statement yields exactly one INDENT trait."""
    assert parse_diagnostics(MID_FILE, "python").errors == [COLON]


def test_nested_end_of_file_header_is_one_trait():
    """A body-less header closed by a DEDENT at the end of the file is still one trait."""
    source = "def f(x):\n    if x:\n"
    assert parse_diagnostics(source, "python").errors == [(18, 19, "INDENT")]


def test_moving_header_to_end_of_file_is_not_a_new_error():
    """Deleting the lines after a body-less header keeps the defect and adds none."""
    original = parse_diagnostics(MID_FILE, "python")
    merged = parse_diagnostics(END_OF_FILE, "python")
    assert merged_is_acceptable(original, merged) == (True, "")


def test_clean_file_has_no_trait():
    """A header whose suite opens yields no trait."""
    assert parse_diagnostics("if x:\n    y = 1\n", "python").errors == []


def test_unterminated_end_of_file_header_is_one_trait():
    """An unterminated last-line header is one trait; moving it there adds none."""
    source = "def f():\n    pass\nif x:"
    assert parse_diagnostics(source, "python").errors == [COLON]
    original = parse_diagnostics(MID_FILE, "python")
    assert merged_is_acceptable(original, parse_diagnostics(source, "python")) == (True, "")
