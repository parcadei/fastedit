---
trdd-id: YYECCRXW
title: Issue 33 undo past the 5-step limit says no undo history
column: todo
status: tasked
created: 2026-11-27T08:12:09+0100
updated: 2026-11-27T08:12:09+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:09+0100
---

# Issue 33 undo past the 5-step limit says no undo history

Source: https://github.com/Emasoft/fastedit/issues/33

## Symptom
After more than 5 edits, `fastedit undo` says `no undo history for <file>` while the file still differs from its original; the revert stops short with a message that blames the history, not the 5-step limit.

## Root cause
✓ VERIFIED: `mcp/backup.BackupStore._prune_per_file` deletes backups beyond `_MAX_BACKUPS_PER_FILE` without a trace, and `pop` deletes the meta with the last backup, so undo cannot tell "never edited" from "history pruned".

## Plan
Persist a per-file pruned-steps record; undo names the 5-step limit when history was pruned (CLI and MCP undo), and the undo that consumes the last surviving backup says so when earlier steps were pruned. The record ages out with the 24 h prune.

## Acceptance
- [ ] Issue reproducer: undo 6 says the history is exhausted at the 5-step limit and earlier changes cannot be reverted; undo 5 warns it was the last available step.
- [ ] A never-edited file keeps the plain `no undo history` message.

## Approval log

- 2026-11-27T08:12:09+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
