---
trdd-id: IAPOF2GZ
title: Issue 36 lines mode counts U+2028 and U+2029 as line breaks
column: complete
status: archived
created: 2026-11-27T08:12:11+0100
updated: 2026-11-29T05:16:07+0100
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
implementation-commits: [5001b2e, 84fe46e, 63932ac]
---

# Issue 36 lines mode counts U+2028 and U+2029 as line breaks

Source: https://github.com/Emasoft/fastedit/issues/36

## Symptom
`--lines` counts U+2028/U+2029 inside a line as line breaks, so line numbers drift from grep/tldr and edits land on the wrong line (or are refused by the parse gate).

## Root cause
✓ VERIFIED: `cli._cmd_edit_locked` builds `original_lines` with `str.splitlines(keepends=True)`, which also splits on U+2028, U+2029, U+0085, \v, \f and \x1c-\x1e. ? INFERRED: symbol paths that index `original_lines` with tree-sitter rows (which count `\n` only) drift the same way below such a character.

## Plan
Decision (2026-11-27): one shared splitter whose line terminators are exactly `\r\n`, `\n` and a bare `\r` (bare-CR files keep working; `detect_line_ending` and `normalize_bare_cr_for_ast` support them; grep differs only on bare-CR files); U+2028, U+2029, U+0085, \v, \f and \x1c-\x1e are line content. Used for every line-addressed view of file content; sweep the call sites in `cli.py`, `mcp/` and `inference/` that index file lines by number.

## Acceptance
- [x] Issue reproducer (U+2028 inside a string on line 2) changes line 3 to `b = 20`.
- [x] Same with U+2029, U+0085 and \f.
- [x] `--replace` of a symbol below such a line edits the right lines.

## Approval log

- 2026-11-27T08:12:11+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T12:55:39+0100 — column → human_review. fixed in 5001b2e and 84fe46e; follow-up TRDD-BSP35SC4
- 2026-11-29T05:16:07+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation

2026-11-27: 5001b2e adds the shared splitter (split_join.split_lines_keepends and split_lines: only CRLF, LF and a bare CR end a line) and uses it in every line-addressed view in cli, mcp and inference; 84fe46e extends it to symbols delete_symbol and move_symbol and to split_join split_by_lines, split_csv_rows and split_markdown_headings.
Tests: tests/test_issue36_unicode_line_separators.py: the reproducer for U+2028, U+2029, U+0085, FF, VT and FS (test_lines_replace_counts_like_grep), --replace, delete and move of a symbol below a separator line, read and diff line counts, bare-CR files.
Remaining: TRDD-BSP35SC4 (backburner) classifies all 88 splitlines references; its inferred group still needs a read one by one.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #36 is closed with a comment.
