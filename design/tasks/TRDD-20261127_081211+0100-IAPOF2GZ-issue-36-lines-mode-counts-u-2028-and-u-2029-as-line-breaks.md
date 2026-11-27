---
trdd-id: IAPOF2GZ
title: Issue 36 lines mode counts U+2028 and U+2029 as line breaks
column: todo
status: tasked
created: 2026-11-27T08:12:11+0100
updated: 2026-11-27T08:12:11+0100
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
- [ ] Issue reproducer (U+2028 inside a string on line 2) changes line 3 to `b = 20`.
- [ ] Same with U+2029, U+0085 and \f.
- [ ] `--replace` of a symbol below such a line edits the right lines.

## Approval log

- 2026-11-27T08:12:11+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
