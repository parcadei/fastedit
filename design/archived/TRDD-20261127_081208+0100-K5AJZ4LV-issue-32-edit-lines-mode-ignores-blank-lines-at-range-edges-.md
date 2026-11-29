---
trdd-id: K5AJZ4LV
title: Issue 32 edit lines mode ignores blank lines at range edges and snippet end
column: complete
status: archived
created: 2026-11-27T08:12:08+0100
updated: 2026-11-29T05:15:29+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:08+0100
implementation-commits: [34bcc2c]
---

# Issue 32 edit lines mode ignores blank lines at range edges and snippet end

Source: https://github.com/Emasoft/fastedit/issues/32

## Symptom
`edit --lines` ignores blank lines at the range edges and trailing blank lines of the snippet: false `No change resulted` refusals (R1, R3) and a wrong `Replaced lines 3-4 (2 line(s)) with 1 line(s)` (R2).

## Root cause
✓ VERIFIED: (1) `cli._inherit_literal_indent` computes the anchor indent with `lstrip()`, which also strips the line terminator, so a blank anchor line yields the indent `"\n"` and every snippet line gets a newline glued in front (R1, R2; R2 even prints "indentation inherited"). (2) The three hermetic primitives strip ALL trailing terminators from the snippet (`.rstrip("\r\n")`), dropping intended trailing blank lines (R3).

## Plan
Indent = leading spaces/tabs only. Strip exactly one final terminator from the snippet. Success messages report what was written.

## Acceptance
- [x] R1 gives `# T\n\nNote line\nnext\n`; R2 gives `# T\n\nNote line X\nnext\n`; R3 gives `x\n}\n\ny\n`.
- [x] `--insert-after "}" --snippet "new\n\n"` inserts `new` and one blank line.

## Approval log

- 2026-11-27T08:12:08+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:29+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #32 is closed with a comment.
