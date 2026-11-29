---
trdd-id: A22MLM9J
title: Issue 35 snippet-is-literal still resolves a leading at-sign as a path
column: complete
status: archived
created: 2026-11-27T08:12:11+0100
updated: 2026-11-29T05:15:44+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:11+0100
implementation-commits: [7da2a4b]
---

# Issue 35 snippet-is-literal still resolves a leading at-sign as a path

Source: https://github.com/Emasoft/fastedit/issues/35

## Symptom
`--snippet-is-literal --snippet "@pytest.mark.slow\n..."` is still resolved as an `@path` (`File name too long` / `file not found`), contrary to the help text. Related: `--replace test_a` with a snippet that omits the decorator drops the decorator silently.

## Root cause
✓ VERIFIED: `cli._resolve_snippet_text_arg` tests the `@path` form before the `literal` flag, although its own docstring calls the literal flag "the way to pass text that starts with @".

## Decision (2026-11-27)
In scope: (1) the literal flag wins over `@path` (also `create --content-is-literal`); (2) a stderr warning, exit 0, when a `--replace` drops decorator lines of the replaced span that the snippet does not restate, naming the dropped lines (the issue asks for a warning; dropping a decorator can be intended).

## Acceptance
- [x] Issue reproducer replaces `test_a` with the decorated text.
- [x] `--snippet @file` without the literal flag still reads the file.
- [x] Replacing a decorated function with an undecorated snippet prints the warning naming `@pytest.mark.slow`.

## Approval log

- 2026-11-27T08:12:11+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:44+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #35 is closed with a comment.
