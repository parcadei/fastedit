from fastedit.inference.boundary_normalize import normalize_boundary_payload


def test_trailing_newline_whitespace_is_normalized():
    assert normalize_boundary_payload("line  \n", "", "append", "eof") == "line\n"


def test_source_context_is_untouched():
    context = "source  \n"
    normalize_boundary_payload("added  \n", context, "append", "eof")
    assert context == "source  \n"


def test_literal_trailing_spaces_are_preserved():
    assert normalize_boundary_payload('value = "text  "  \n', "", "append", "eof") == 'value = "text  "\n'


def test_markdown_list_indent_is_inherited():
    assert normalize_boundary_payload("continued\n", "  - item\n", "append", "eof", "markdown") == "  continued\n"


def test_crlf_payload_is_canonicalized_before_eol_encoding():
    assert normalize_boundary_payload("one\r\ntwo  ", "", "append", "eof") == "one\ntwo"
