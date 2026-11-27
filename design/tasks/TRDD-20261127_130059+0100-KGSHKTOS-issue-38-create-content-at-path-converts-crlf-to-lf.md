---
trdd-id: KGSHKTOS
title: Issue 38 create content at-path converts CRLF to LF
column: todo
status: tasked
created: 2026-11-27T13:00:59+0100
updated: 2026-11-27T13:00:59+0100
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
---

# Issue 38 create content at-path converts CRLF to LF

Source: https://github.com/Emasoft/fastedit/issues/38

## Symptom
`fastedit create f --content @path`, and `--content <path>` when the path names an existing file, write a CRLF source file as LF. `--content-file`, `--content -` and piped stdin keep the bytes.

## Root cause
? INFERRED (from the issue, filed by this session while fixing issue 37): `cli._resolve_text_arg_with_origin` reads both forms with `Path.read_text(encoding="utf-8")`, whose universal-newline translation turns CRLF and a bare CR into LF. Verify before fixing.

## Constraint
`--snippet @path` shares the resolver. Edit paths normalize the snippet to the target file line ending, and the hermetic line primitives split a snippet on that ending, so reading bytes there could leave stray CR characters in an LF file. Keep the snippet behaviour unless a test proves the change safe.

## Acceptance
- [ ] `create --content @path` and `create --content <existing path>` on a CRLF file write the same bytes as `--content-file`.
- [ ] `--snippet @path` edits behave as before (existing tests pass).
- [ ] Inline `--content` text keeps the issue 37 final-newline rule.

## Approval log

- 2026-11-27T13:00:59+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
