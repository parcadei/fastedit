from __future__ import annotations

from fastedit.inference.explicit_repair import declared_signature_repair


def test_repairs_missing_colon_with_only_declared_line_changed() -> None:
    original = "def alpha(x)\n    first = x\n    return first\n\nkeep = 1\n"
    snippet = "def alpha(x):\n    first = x\n    return first\n"
    assert declared_signature_repair(original, snippet, "alpha", "python") == (
        "def alpha(x):\n    first = x\n    return first\n\nkeep = 1\n"
    )


def test_absent_correction_is_not_inferred() -> None:
    original = "def alpha(x)\n    first = x\n    return first\n"
    snippet = "def alpha(y):\n    first = x\n    return first\n"
    assert declared_signature_repair(original, snippet, "alpha", "python") is None


def test_duplicate_target_with_same_body_is_ambiguous() -> None:
    original = (
        "def alpha(x)\n    first = x\n    return first\n\n"
        "def alpha(x)\n    first = x\n    return first\n"
    )
    snippet = "def alpha(x):\n    first = x\n    return first\n"
    assert declared_signature_repair(original, snippet, "alpha", "python") is None


def test_identifier_sequence_change_is_not_allowed() -> None:
    original = "def alpha(x)\n    first = x\n    return first\n"
    snippet = "def alpha(y):\n    first = y\n    return first\n"
    assert declared_signature_repair(original, snippet, "alpha", "python") is None


def test_unrelated_existing_defect_is_preserved() -> None:
    original = (
        "def alpha(x)\n    first = x\n    return first\n\n"
        "def broken(:\n    pass\n"
    )
    snippet = "def alpha(x):\n    first = x\n    return first\n"
    repaired = declared_signature_repair(original, snippet, "alpha", "python")
    assert repaired == original.replace("def alpha(x)\n", "def alpha(x):\n", 1)


def test_marker_directive_is_removed_but_string_marker_is_content() -> None:
    original = 'def alpha(x)\n    first = "# ... existing code ..."\n    return first\n'
    snippet = (
        'def alpha(x):\n    first = "# ... existing code ..."\n'
        '    return first\n# ... existing code ...\n'
    )
    assert declared_signature_repair(original, snippet, "alpha", "python") == (
        'def alpha(x):\n    first = "# ... existing code ..."\n    return first\n'
    )
