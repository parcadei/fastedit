---
trdd-id: YYECCRXW
title: Issue 33 undo past the 5-step limit says no undo history
column: complete
status: archived
created: 2026-11-27T08:12:09+0100
updated: 2026-11-29T05:15:36+0100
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
implementation-commits: [a2d255e]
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
- [x] Issue reproducer: undo 6 says the history is exhausted at the 5-step limit and earlier changes cannot be reverted; undo 5 warns it was the last available step.
- [x] A never-edited file keeps the plain `no undo history` message.

## Approval log

- 2026-11-27T08:12:09+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T12:56:07+0100 — column → human_review. fixed in a2d255e
- 2026-11-29T05:15:36+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation plan (2026-11-27)

Store: BackupStore._prune_per_file adds every backup it drops to a per-file count in <hash>.pruned (new _pruned_path and pruned_steps); _prune_old ages the record out after 24 h; pop keeps it when the last backup goes.
Messages: module helpers undo_history_exhausted_message(file_path, pruned) and last_undo_step_warning(file_path, pruned) in mcp/backup.py, shared by the CLI and MCP undo.
CLI _cmd_undo_locked and MCP fast_undo: no backup left gives the exhausted message when pruned > 0, else the plain one; a pop that empties the history while pruned > 0 adds the warning.
Tests: tests/test_issue33_undo_pruned_history.py with the CLI reproducer (7 insert-after edits, 6 undos), a never-edited file, the 24 h ageing of the record, and MCP fast_undo through the fake-context harness of test_lang_attributes.

## Implementation

2026-11-27: a2d255e. The store counts dropped steps in <hash>.pruned (aged out after 24 h with the backups); CLI undo and MCP fast_undo name the 5-edit limit when the history is exhausted, and warn on the undo that consumes the last surviving backup while earlier steps were pruned.
Decision: the pruned-steps record is advisory. A record that cannot be read, parsed or written is logged and counted as 0, and never blocks an edit, an undo or opening the store. This is a deliberate exception to the fail-fast rule: an earlier fail-loud draft lost the popped backup in the MCP undo and failed every save past the cap. The owner can overrule it.
Tests: tests/test_issue33_undo_pruned_history.py (13 tests): the CLI reproducer, never-edited and within-limit messages, the store count and its ageing, the MCP warning and limit message, the count surviving a later edit, and damaged, unreadable, unwritable and unremovable records.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #33 is closed with a comment.
