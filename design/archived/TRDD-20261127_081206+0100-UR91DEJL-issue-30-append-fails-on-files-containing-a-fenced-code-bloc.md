---
trdd-id: UR91DEJL
title: Issue 30 append fails on files containing a fenced code block
column: complete
status: archived
created: 2026-11-27T08:12:06+0100
updated: 2026-11-29T05:15:05+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:06+0100
implementation-commits: [336a810]
---

# Issue 30 append fails on files containing a fenced code block

Source: https://github.com/Emasoft/fastedit/issues/30

## Symptom
`fastedit append` fails on files containing a fenced code block: R1 duplicate payload with `<|im_end|>`, R2 `worker timed out`, R3 `each whitespace marker must appear exactly once`, R4 payload put inside the fence, R5 `Unclosed Markdown fence in bounded context` on a file whose fences are balanced.

## Root cause
✓ VERIFIED: R1-R4 come from the model echo step (see the issue-25 card). ? INFERRED: R5 is raised by `inference/append_plan.py` when the 1024-byte tail context cuts a fence in half; the whole file is balanced. With hermetic placement no model reads that context, so a cut fence in the context is not a defect of the file; the whole-file gate `_validate_boundary_syntax` still refuses a candidate that adds an unclosed fence.

## Acceptance
- [x] R1, R2 (payload starting with a blank line), R3, R4 and an R5-shaped file (balanced fence spanning more than the 1024-byte tail) all succeed, byte-exact against hand-written expected files.
- [x] A payload that opens a fence without closing it is still refused, file unchanged.

## Approval log

- 2026-11-27T08:12:06+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:05+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #30 is closed with a comment.
