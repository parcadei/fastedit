---
trdd-id: BK68GALA
title: tree_sitter Language built from an int pointer is deprecated for the Dockerfile and Perl grammars
column: complete
status: archived
created: 2026-11-28T20:37:23+0100
updated: 2026-11-29T05:13:52+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-28T20:37:23+0100
implementation-commits: [ccbf552]
---

# tree_sitter Language built from an int pointer is deprecated for the Dockerfile and Perl grammars

## Problem
`_language_from_module` in `src/fastedit/data_gen/ast_analyzer.py` (lines 531-542) builds a grammar with `tree_sitter.Language(capsule)`. The packages tree-sitter-dockerfile 0.2.0 and tree-sitter-perl 2.0.0 return a plain `int` from `language()`, not a `PyCapsule`, so tree-sitter 0.25.2 warns `DeprecationWarning: int argument support is deprecated` (raised at line 542).

## Evidence
- The default test tier at aa692c8 (2026-11-28) printed the warning for `tests/test_b3_symbol_anchoring.py::test_format_symbol_map[Container.dockerfile-dockerfile-expected8]` and `tests/test_golden_matrix.py::test_census_fixture_original_parses_clean[perl:census-original-parses-clean]`.
- A probe on 2026-11-28 called `language()` on all 35 installed standalone grammar packages: only `tree_sitter_dockerfile` and `tree_sitter_perl` return `int`; the other 33 return `PyCapsule`. Grammars loaded through tree-sitter-language-pack 0.13.0 were not probed.
- The call came in with dbecee4 (2026-09-19), before the work on issues 25 to 40.

## Risk
A tree-sitter release that removes int support would make `tree_sitter.Language(...)` reject these two grammars, so Dockerfile and Perl files would stop parsing.

## Not decided
Which fix: newer grammar packages that return a capsule (not yet checked), loading Dockerfile and Perl from tree-sitter-language-pack, or converting an integer generically in `_language_from_module`. CLAUDE.md forbids a per-language branch.

## Acceptance
- [x] The default test tier runs with no `int argument support is deprecated` warning.
- [x] The two tests named under Evidence still pass.
- [x] Loading every installed grammar raises no DeprecationWarning.

## Approval log

- 2026-11-28T20:37:23+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:13:52+0100 — COMPLETE by main-agent@fastedit. fixed in ccbf552; shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: fixed in ccbf552, which wraps a raw int grammar pointer in a PyCapsule before tree_sitter.Language. The default tier at 75a61c8 passed (3210 passed, 41 skipped) with no 'int argument support is deprecated' warning; its 2 warnings are SWIG import warnings. tests/test_grammar_int_pointer.py loads Dockerfile and Perl with that warning raised as an error, and get_language resolved all 37 declared languages with every warning raised as an error.
