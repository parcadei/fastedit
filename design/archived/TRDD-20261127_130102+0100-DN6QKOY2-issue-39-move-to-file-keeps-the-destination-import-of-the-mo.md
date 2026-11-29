---
trdd-id: DN6QKOY2
title: Issue 39 move-to-file keeps the destination import of the moved symbol
column: complete
status: archived
created: 2026-11-27T13:01:02+0100
updated: 2026-11-29T05:16:22+0100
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
implementation-commits: [a798859]
---

# Issue 39 move-to-file keeps the destination import of the moved symbol

Source: https://github.com/Emasoft/fastedit/issues/39 (filed from the llm-externalizer session; no other session works on it)

## Symptom
`fastedit move-to-file betaFn src/lib.ts src/app.ts` moves the definition and rewrites the imports of other files, but app.ts keeps `import { betaFn } from "./lib"` beside the moved definition (a duplicate binding), and lib.ts is left empty. Exit 0.

## Root cause
✓ VERIFIED (read in move_to_file.py on 2026-11-27; fixed in a798859): import refs in the destination file were skipped on purpose, so the destination kept importing the name it now defines.

## Acceptance
- [x] Issue reproducer: app.ts no longer imports betaFn and defines it; consumer.ts imports it from ./app.
- [x] A destination import of several names drops only the moved name.
- [x] A source file left with no content gets a warning on stderr.

## Approval log

- 2026-11-27T13:01:02+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T13:24:06+0100 — column → human_review. fixed in a798859
- 2026-11-29T05:16:22+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation

2026-11-27: a798859. Root cause confirmed by reading move_to_file: import refs in the destination file were skipped on purpose (they would be self-imports), so the destination kept importing the name it now defines.
Fix: _plan_destination_imports reuses each family rewriter. An unsplit rewrite drops the line; a split rewrite keeps the residual, narrowed to the other names and given the line ending of the line it replaces; a residual equal to the line (a Rust glob) changes nothing. Aliased imports, Swift and Elixir module imports and lines the rewriter cannot handle stay unchanged for manual review. Only the families in _DROPPABLE_DESTINATION_IMPORT_FAMILIES can lose a line; file-named families keep the old skip.
The edits are in-place overrides applied by _insert_into_destination, so the --after anchor still resolves and the destination is written once. An emptied source adds a MoveToFilePlan.warnings entry, printed to stderr by the CLI and appended by MCP. Cosmetic limit: blank lines after a dropped top-of-file import stay.
Tests: tests/test_issue39_move_to_file_destination_import.py (14 tests; 10 of the first 11 failed before the fix); test_fast_move_to_file, test_hardening_cross_language and test_hardening_properties_integration pass.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #39 is closed with a comment.
