"""Grammar wheels that return a raw int pointer load with no deprecation warning.

TRDD-BK68GALA: tree-sitter-dockerfile 0.2.0 and tree-sitter-perl 2.0.0 return
``language()`` as a plain int, which tree-sitter 0.25 accepts with "int argument
support is deprecated". ``_language_from_module`` wraps it in a capsule first.
"""

import warnings

import pytest
import tree_sitter

from fastedit.data_gen import ast_analyzer as aa


@pytest.mark.parametrize(
    ("module_name", "source"),
    [
        ("tree_sitter_dockerfile", b"FROM alpine\nRUN echo hi\n"),
        ("tree_sitter_perl", b"my $x = 1;\nprint $x;\n"),
    ],
)
def test_int_pointer_grammar_builds_without_deprecation(module_name, source):
    """A wheel whose language() returns an int builds a working Language and warns nothing."""
    module = pytest.importorskip(module_name)
    if not isinstance(module.language(), int):
        pytest.skip(
            f"{module_name} now returns a capsule, so the int path is not exercised here"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        language = aa._language_from_module(module, "language")
    assert isinstance(language, tree_sitter.Language)
    tree = tree_sitter.Parser(language).parse(source)
    assert not tree.root_node.has_error


def test_capsule_grammar_is_passed_through():
    """A wheel that already returns a PyCapsule still loads unchanged."""
    module = pytest.importorskip("tree_sitter_python")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        language = aa._language_from_module(module, "language")
    tree = tree_sitter.Parser(language).parse(b"x = 1\n")
    assert not tree.root_node.has_error


def test_missing_entry_returns_none():
    """An attribute the module does not have yields None, not an error."""
    module = pytest.importorskip("tree_sitter_python")
    assert aa._language_from_module(module, "language_does_not_exist") is None
