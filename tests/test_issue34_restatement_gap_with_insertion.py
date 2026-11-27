"""Issue #34 — a restatement gap that drops an original while the snippet
declares a new line in that same gap must be refused by the deterministic gate.

Reproducer: adding a comment line to a snippet that also changes one list line
used to disable the whole-span / leading-run restatement gates, so the
unmentioned original survived beside its replacement (duplicate lines) with
exit 0. For the short reproducer line the same snippet WITHOUT the comment was
already refused; for a longer line (rename-pairing justifies the drop) BOTH
shapes were accepted until the gate also required the justified original to be
gone from the splice. Unit level: no model, no CLI — the splice is built with
`deterministic_edit` and judged by the gate the CLI uses.
"""

from __future__ import annotations

from fastedit.inference.chunked_merge import _deterministic_result_unfaithful_reason
from fastedit.inference.text_match import deterministic_edit


def _gate(original: str, snippet: str) -> str | None:
    edited = deterministic_edit(original, snippet)
    assert edited is not None, "deterministic_edit declined; the gate is not reached"
    return _deterministic_result_unfaithful_reason(original, edited, snippet)


ORIG_K = "def f():\n    return g(\n        [\"a\", \"b\"],\n        k=1,\n    )\n"
ORIG_ENV = "def f():\n    return g(\n        [\"a\", \"b\"],\n        env=env,\n    )\n"


def test_v1_comment_plus_changed_list_line_is_refused():
    """Comment added and one list line changed: the dropped original is named."""
    snippet = (
        "def f():\n    # why\n    return g(\n        [h(\"a\"), \"b\"],\n"
        "        k=1,\n    )\n"
    )
    reason = _gate(ORIG_K, snippet)
    assert reason is not None
    assert "[\"a\", \"b\"]," in reason


def test_v4_comment_plus_changed_list_line_env_is_refused():
    """Same shape with env=env, as the trailing anchor: still refused."""
    snippet = (
        "def f():\n    # why\n    return g(\n        [h(\"a\"), \"b\"],\n"
        "        env=env,\n    )\n"
    )
    reason = _gate(ORIG_ENV, snippet)
    assert reason is not None
    assert "[\"a\", \"b\"]," in reason


def test_v4b_two_originals_replaced_by_two_new_lines_is_refused():
    """Original `k=1,` replaced by `env=env,` and the list line changed, plus a comment: refused."""
    snippet = (
        "def f():\n    # why\n    return g(\n        [h(\"a\"), \"b\"],\n"
        "        env=env,\n    )\n"
    )
    reason = _gate(ORIG_K, snippet)
    # both originals are dropped; the gate names the first unjustified one
    assert reason == "original line 'k=1,' dropped without a unique replacement"


def test_control_comment_added_everything_restated_is_faithful():
    """Comment added, every original restated, no line changed: faithful."""
    snippet = (
        "def f():\n    # why\n    return g(\n        [\"a\", \"b\"],\n"
        "        k=1,\n    )\n"
    )
    assert _gate(ORIG_K, snippet) is None


def test_control_one_changed_line_without_comment_still_refused():
    """The already-caught whole-span restatement shape stays refused."""
    snippet = (
        "def f():\n    return g(\n        [h(\"a\"), \"b\"],\n        k=1,\n    )\n"
    )
    reason = _gate(ORIG_K, snippet)
    assert reason is not None
    assert "[\"a\", \"b\"]," in reason

LONG_ORIG = (
    "def f():\n    return g(\n        [\"alpha\", \"beta\"],\n        k=1,\n    )\n"
)
LONG_REASON = (
    "declared replacement left the original in place: '[\"alpha\", \"beta\"],' "
    "survives beside the new line it was replaced by"
)


def test_long_line_with_comment_duplicate_is_refused():
    """A rename-justified replaced line still present in the splice is refused."""
    snippet = (
        "def f():\n    # why\n    return g(\n        [h(\"alpha\"), \"beta\"],\n"
        "        k=1,\n    )\n"
    )
    assert _gate(LONG_ORIG, snippet) == LONG_REASON


def test_long_line_without_comment_duplicate_is_refused():
    """Same long-line shape without the comment: refused as well."""
    snippet = (
        "def f():\n    return g(\n        [h(\"alpha\"), \"beta\"],\n        k=1,\n    )\n"
    )
    assert _gate(LONG_ORIG, snippet) == LONG_REASON

DUP_ORIG = (
    "def f():\n    print(\"value is here\")\n    y = 2\n"
    "    print(\"value is here\")\n    return y\n"
)
DUP_SNIPPET = (
    "def f():\n    print(\"value is here\")\n    y = 2\n"
    "    print(\"value is there\")\n    return y\n"
)


def test_duplicated_original_line_genuinely_replaced_is_accepted():
    """A replaced line whose text also occurs elsewhere: one copy gone is faithful."""
    # The splice below really replaced the second copy (one copy left).
    assert (
        _deterministic_result_unfaithful_reason(DUP_ORIG, DUP_SNIPPET, DUP_SNIPPET)
        is None
    )


def test_duplicated_original_line_kept_beside_replacement_is_refused():
    """Both copies kept beside the new line: refused, naming the kept line."""
    kept_both = (
        "def f():\n    print(\"value is here\")\n    y = 2\n"
        "    print(\"value is here\")\n    print(\"value is there\")\n    return y\n"
    )
    reason = _deterministic_result_unfaithful_reason(DUP_ORIG, kept_both, DUP_SNIPPET)
    assert reason == (
        "declared replacement left the original in place: "
        "'print(\"value is here\")' survives beside the new line it was replaced by"
    )

def test_control_partial_insertion_between_nonadjacent_anchors_stays_faithful():
    """Partial snippet a, new, c with b unmentioned keeps preserve-by-default."""
    original = "def f():\n    a = 1\n    b = 2\n    c = 3\n    return a\n"
    snippet = "    a = 1\n    new = 0\n    c = 3\n"
    assert _gate(original, snippet) is None


def test_control_prepended_signature_then_new_line_then_later_anchor_stays_faithful():
    """Auto-prepended signature, one new line, later anchor: not a restatement."""
    original = "def f():\n    a = 1\n    b = 2\n    c = 3\n    return a\n"
    snippet = "def f():\n    new = 0\n    c = 3\n"
    edited = deterministic_edit(original, snippet, prepend_signature_lines=1)
    assert edited is not None
    assert _deterministic_result_unfaithful_reason(original, edited, snippet, 1) is None
