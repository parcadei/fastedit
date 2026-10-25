"""Tests for conservative valid-tail inference."""

from fastedit.inference.tail_target import locate_valid_tail


def test_broken_prefix_allows_valid_beta_tail():
    original = "broken (\ndef alpha():\n    return 1\n\ndef beta():\n    return 2\n"
    snippet = "def beta():\n    return 2\n"
    assert locate_valid_tail(original, snippet, "beta", "sample.py", "python") == (5, 6)


def test_later_peer_definition_rejects_tail():
    original = "def beta():\n    return 2\n\ndef gamma():\n    return 3\n"
    snippet = "def beta():\n    return 2\n"
    assert locate_valid_tail(original, snippet, "beta", "sample.py", "python") is None


def test_duplicate_header_rejects_anchor():
    original = "def beta():\n    return 1\n\ndef beta():\n    return 2\n"
    snippet = "def beta():\n    return 2\n"
    assert locate_valid_tail(original, snippet, "beta", "sample.py", "python") is None


def test_oversized_tail_rejected():
    original = "def beta():\n    return '" + ("x" * 100) + "'\n"
    snippet = "def beta():\n    return 2\n"
    assert locate_valid_tail(original, snippet, "beta", "sample.py", "python", max_chars=20) is None
