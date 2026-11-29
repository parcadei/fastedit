---
trdd-id: KGSHKTOS
title: Issue 38 create content at-path converts CRLF to LF
column: complete
status: archived
created: 2026-11-27T13:00:59+0100
updated: 2026-11-29T05:16:16+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T13:00:59+0100
implementation-commits: [fdd2988, 7061967]
---

# Issue 38 create content at-path converts CRLF to LF

Source: https://github.com/Emasoft/fastedit/issues/38

## Symptom
`fastedit create f --content @path`, and `--content <path>` when the path names an existing file, write a CRLF source file as LF. `--content-file`, `--content -` and piped stdin keep the bytes.

## Root cause
✓ VERIFIED (read in cli.py on 2026-11-27; fixed in fdd2988): `cli._resolve_text_arg_with_origin` read both forms with `Path.read_text(encoding="utf-8")`, whose universal-newline translation turns CRLF and a bare CR into LF.

## Constraint
`--snippet @path` shares the resolver. Edit paths normalize the snippet to the target file line ending, and the hermetic line primitives split a snippet on that ending, so reading bytes there could leave stray CR characters in an LF file. Keep the snippet behaviour unless a test proves the change safe.

## Acceptance
- [x] `create --content @path` and `create --content <existing path>` on a CRLF file write the same bytes as `--content-file`.
- [x] `--snippet @path` edits behave as before (existing tests pass).
- [x] Inline `--content` text keeps the issue 37 final-newline rule.

## Approval log

- 2026-11-27T13:00:59+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T13:23:54+0100 — column → human_review. fixed in fdd2988
- 2026-11-29T05:16:16+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation

2026-11-27: fdd2988. Root cause confirmed by reading cli.py: both the @path branch and the auto-read branch of _resolve_text_arg_with_origin used Path.read_text, whose universal-newline translation turned CRLF and a bare CR into LF.
Fix: a keep_line_endings flag makes _read_text_arg_file decode the raw bytes; only create sets it, so edit snippets keep the universal-newline read. The create line count and the auto-read note count lines with split_lines_keepends, so a bare-CR file is not reported as one line.
Docs say file or stdin content keeps its line endings, not byte for byte: create --force over a file with a UTF-8 BOM restores the BOM.
Tests: tests/test_issue38_create_at_path_line_endings.py (5 cases; 4 failed before the fix); test_cli, test_cli_create_duplicate, test_issue35, test_issue37 and test_issue26_27_32_line_terminators pass.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #38 is closed with a comment.
