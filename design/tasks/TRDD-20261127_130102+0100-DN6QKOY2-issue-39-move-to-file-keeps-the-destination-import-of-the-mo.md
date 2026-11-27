---
trdd-id: DN6QKOY2
title: Issue 39 move-to-file keeps the destination import of the moved symbol
column: todo
status: tasked
created: 2026-11-27T13:01:02+0100
updated: 2026-11-27T13:01:02+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T13:01:02+0100
---

# Issue 39 move-to-file keeps the destination import of the moved symbol

Source: https://github.com/Emasoft/fastedit/issues/39 (filed from the llm-externalizer session; no other session works on it)

## Symptom
`fastedit move-to-file betaFn src/lib.ts src/app.ts` moves the definition and rewrites the imports of other files, but app.ts keeps `import { betaFn } from "./lib"` beside the moved definition (a duplicate binding), and lib.ts is left empty. Exit 0.

## Root cause
✗ UNCERTAIN: not investigated yet.

## Acceptance
- [ ] Issue reproducer: app.ts no longer imports betaFn and defines it; consumer.ts imports it from ./app.
- [ ] A destination import of several names drops only the moved name.
- [ ] A source file left with no content gets a warning on stderr.

## Approval log

- 2026-11-27T13:01:02+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
