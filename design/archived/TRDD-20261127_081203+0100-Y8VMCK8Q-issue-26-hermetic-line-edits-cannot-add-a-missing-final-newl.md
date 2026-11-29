---
trdd-id: Y8VMCK8Q
title: Issue 26 hermetic line edits cannot add a missing final newline
column: complete
status: archived
created: 2026-11-27T08:12:03+0100
updated: 2026-11-29T05:14:50+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:03+0100
implementation-commits: [34bcc2c]
---

# Issue 26 hermetic line edits cannot add a missing final newline

Source: https://github.com/Emasoft/fastedit/issues/26

## Symptom
No edit can add a missing final newline: `--replace-literal "line two" --snippet "line two\n"` on `line one\nline two` is refused as `No change resulted`.

## Root cause
✓ VERIFIED: every primitive funnels through `chunked_merge._normalize_merged_eol`, whose B31 policy strips any final terminator when the original had none. The hermetic primitives also `.rstrip("\r\n")` the snippet, so its explicit terminator is gone before the splice.

## Decision (2026-11-27)
In the hermetic line primitives (`--lines`, `--replace-literal`, `--insert-after/--insert-before`), when the produced lines become the end of the file and the snippet explicitly ends with a line terminator, the file ends exactly as the snippet ends (its terminator and any trailing blank lines, in the file convention; see the clarification below). They never remove an existing final newline. Model and symbol paths keep B31 unchanged (it protects against spurious model-added terminators).
Not covered: symbol and heading `--replace` (the anchored SKILL.md case of the issue) keep B31; a missing final newline is added with `--lines N:N` or `--replace-literal` on the last line and a snippet that ends with a newline.
Clarification: when the snippet becomes the end of the file and ends with a terminator, the file ends exactly as the snippet ends, its trailing blank lines included (`x\n}` with `--lines 2:2` and snippet `}\n\n` gives `x\n}\n\n`).

## Acceptance
- [x] The issue reproducer ends with `\n`, exit 0.
- [x] `--lines 2:2 --snippet "line two"` (no terminator) on the same file keeps it unterminated.
- [x] Tests pinning B31 for the model path still pass.

## Approval log

- 2026-11-27T08:12:03+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:14:50+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Evidence

B31 for the model path is pinned by tests/test_encoding_matrix.py (TestCentralEolNormalizer and test_no_trailing_newline_file_replace_result_is_exact): 67 passed on 2026-11-27 at 40e337b. tests/test_structural_edges.py and tests/test_text_anchor_chunking.py also mention B31 and are not cited as evidence here.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #26 is closed with a comment.
