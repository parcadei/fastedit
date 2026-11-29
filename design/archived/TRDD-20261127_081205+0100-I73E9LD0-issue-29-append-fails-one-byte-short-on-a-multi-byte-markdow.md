---
trdd-id: I73E9LD0
title: Issue 29 append fails one byte short on a multi-byte Markdown list
column: complete
status: archived
created: 2026-11-27T08:12:05+0100
updated: 2026-11-29T05:15:01+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:05+0100
implementation-commits: [336a810]
---

# Issue 29 append fails one byte short on a multi-byte Markdown list

Source: https://github.com/Emasoft/fastedit/issues/29

## Symptom
`fastedit append` on a 43-line Markdown list (UTF-8 em dashes) fails with `Boundary merge failed ... missing payload region ... candidate length N, expected N+1`; the file is unchanged.

## Root cause
✓ VERIFIED (code read): the model must retype the bounded context plus the payload byte for byte, and `validate_insertion` rejects any difference. The 1-byte shortfall is the model dropping a byte. ? INFERRED: which byte (multi-byte character or final newline) was not measured. Fixed by the hermetic placement of the issue-25 card.

## Acceptance
- [x] The masked `synth.md` from the issue (saved copy) plus `fastedit append synth.md --content "- [X](x.md) — y"` exits 0 and the file equals the original plus that line and a newline.
- [x] Regression test with a multi-byte list file.

## Approval log

- 2026-11-27T08:12:05+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:01+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #29 is closed with a comment.
