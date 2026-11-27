---
trdd-id: FVHDA298
title: Issue 27 insert-after on an unterminated last line glues the snippet onto it
column: human_review
status: tasked
created: 2026-11-27T08:12:04+0100
updated: 2026-11-27T09:27:12+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:04+0100
implementation-commits: [34bcc2c]
---

# Issue 27 insert-after on an unterminated last line glues the snippet onto it

Source: https://github.com/Emasoft/fastedit/issues/27

## Symptom
`edit --insert-after body --snippet more` on `# T\n\nbody` (no final newline) writes `bodymore`, exit 0.

## Root cause
✓ VERIFIED: `cli._apply_insert_after_before` splices snippet lines after the anchor line object as read; the last line has no terminator, so the join glues them. `_normalize_merged_eol` then strips the final newline.

## Plan
Give an unterminated anchor line the file line ending before splicing after it. The new last line follows the final-newline decision of the issue-26 card (snippet `more` gives `body\nmore`, snippet `more\n` gives `body\nmore\n`).

## Acceptance
- [x] Issue reproducer gives `# T\n\nbody\nmore`, and with a terminated snippet `# T\n\nbody\nmore\n`.
- [x] Same for `.txt` (`x\ny` insert-after y with z gives `x\ny\nz`).

## Approval log

- 2026-11-27T08:12:04+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
