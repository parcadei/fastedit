---
trdd-id: V9U4HG5U
title: Issue 37 create content writes no final newline
column: todo
status: tasked
created: 2026-11-27T08:12:12+0100
updated: 2026-11-27T08:12:12+0100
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
- [ ] Issue reproducer ends with `\n`; the reported line count is still 2.
- [ ] `--content-file` and stdin keep the exact bytes.

## Approval log

- 2026-11-27T08:12:12+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
