---
trdd-id: 2DHO00TW
title: Batch job append and prepend still route through the model echo step
column: backburner
status: tasked
created: 2026-11-27T08:12:13+0100
updated: 2026-11-27T08:12:13+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: refactor
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:13+0100
---

# Batch job append and prepend still route through the model echo step

Follow-up of the issue-25 card (found 2026-11-27, not a GitHub issue).

## Symptom
`fastedit job` batch append/prepend (`batch_boundary.py`, `make_boundary_generator`) still sends every file through the model echo step (`boundary_edit._model_candidate`), which can only reproduce the bytes `_expected_insert` already computed, or fail.

## Plan
After the CLI append/prepend go hermetic, give the batch planner the same hermetic placement and retire the model generator, the model budget and the stress test that measures it. Kept out of the issue fixes to keep each change bounded.

## Acceptance
- [ ] Batch append/prepend plans need no model and produce the same bytes as `fastedit append`.

## Approval log

- 2026-11-27T08:12:13+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
