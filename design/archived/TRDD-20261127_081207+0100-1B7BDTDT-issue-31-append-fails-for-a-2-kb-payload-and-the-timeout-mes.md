---
trdd-id: 1B7BDTDT
title: Issue 31 append fails for a 2 KB payload and the timeout message names no limit
column: complete
status: archived
created: 2026-11-27T08:12:07+0100
updated: 2026-11-29T05:15:25+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:07+0100
implementation-commits: [336a810]
---

# Issue 31 append fails for a 2 KB payload and the timeout message names no limit

Source: https://github.com/Emasoft/fastedit/issues/31

## Symptom
A ~2 KB, long-line payload on a fence-free Markdown file fails: `missing payload region ... candidate length 2785, expected 3038` (the model dropped 253 bytes) or `worker timed out` with no detail. `fastedit append --help` gives no help text or default for `--timeout`, `--max-attempts`, `--as-last-member`.

## Root cause
✓ VERIFIED: model echo step (issue-25 card). ? INFERRED: the 60 s `--timeout` default of `boundary_cli.py` is the limit that fired (the reporter run was not observed); `queue_wait` (600 s) cannot fire at 60 s.

## Plan
Hermetic placement removes the worker, so `--timeout`, `--max-attempts`, `--model-path`, `--cache-dir` do nothing for append/prepend and are removed (no legacy flags). `--as-last-member` and `--after-prologue` get help text naming the supported formats.

## Acceptance
- [x] The synthetic reproducer of the issue (seed 7) succeeds, the payload lands after the last line byte for byte (trailing whitespace of added lines stripped).
- [x] `fastedit append --help` documents every remaining flag.

## Approval log

- 2026-11-27T08:12:07+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:25+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #31 is closed with a comment.
