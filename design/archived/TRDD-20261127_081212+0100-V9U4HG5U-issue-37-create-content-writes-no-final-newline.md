---
trdd-id: V9U4HG5U
title: Issue 37 create content writes no final newline
column: complete
status: archived
created: 2026-11-27T08:12:12+0100
updated: 2026-11-29T05:16:12+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:12+0100
implementation-commits: [5c0dc5f, d7c2993]
---

# Issue 37 create content writes no final newline

Source: https://github.com/Emasoft/fastedit/issues/37

## Symptom
`fastedit create f.md --content "line one\nline two"` writes no final newline, so new Markdown files fail MD047.

## Root cause
✓ VERIFIED: `cli.cmd_create` writes the decoded content verbatim.

## Decision (2026-11-27)
Inline `--content <text>` gets one final line terminator (in the content own convention, CRLF if it uses CRLF) when non-empty and missing one. `--content @path`, `--content -`, `--content-file` and piped stdin stay byte-exact, which is how a file without a final newline is still created. Help text and SKILL.md say so.

## Acceptance
- [x] Issue reproducer ends with `\n`; the reported line count is still 2.
- [x] `--content-file` and stdin keep the exact bytes.

## Approval log

- 2026-11-27T08:12:12+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T12:55:53+0100 — column → human_review. fixed in 5c0dc5f and d7c2993
- 2026-11-29T05:16:12+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation

2026-11-27: 5c0dc5f gives non-empty inline --content text (and --content-is-literal text) one final line terminator when it lacks one, CRLF when the text uses CRLF; d7c2993 corrects the help and SKILL.md wording.
Tests: tests/test_issue37_create_final_newline.py (10 tests): the reproducer with its (2 lines) report, CRLF text, already-terminated text, literal text, @path, an auto-read path, --content-file, --content - and plain stdin byte-exact.
Found while testing: --content @path converts CRLF to LF; filed as issue 38.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #37 is closed with a comment.
