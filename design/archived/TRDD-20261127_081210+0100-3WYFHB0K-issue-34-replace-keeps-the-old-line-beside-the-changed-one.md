---
trdd-id: 3WYFHB0K
title: Issue 34 replace keeps the old line beside the changed one
column: complete
status: archived
created: 2026-11-27T08:12:10+0100
updated: 2026-11-29T05:15:40+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:10+0100
implementation-commits: [6915981]
---

# Issue 34 replace keeps the old line beside the changed one

Source: https://github.com/Emasoft/fastedit/issues/34

## Symptom
`edit a.py --replace f` with a snippet that restates the whole function, changes one line inside a multi-line call and adds a comment line keeps the OLD line beside the new one, exit 0 (silent duplication).

## Root cause
✗ UNCERTAIN: not yet traced. The issue notes that the same snippet without the comment takes the validated model path correctly, and that trailing keyword lines (`k=1,`, `env=env,`) trigger the defect while a short positional `c,` does not. Suspect the deterministic replace / content-faithfulness path in `cli._try_deterministic_replace` or `inference/text_match.py` treating the changed line as an insertion.

## Plan
Encode the five variants of the issue as one parametrized test first, trace the path that writes the duplicate, fix the root cause. Candidate gate: a marker-free snippet that restates the whole definition must produce a span equal to the snippet (modulo indentation); otherwise refuse.

## Acceptance
- [x] All five variants give the intended function (old line replaced, comment added), or refuse with exit 1; none writes a duplicate.

## Approval log

- 2026-11-27T08:12:10+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:15:40+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Decision (2026-11-27)

The leading restated run skips pure-insertion lines (narrowed from judging every gap, which would refuse faithful partial-insertion snippets under preserve-by-default). Deeper root cause: the gate justified a drop by rename pairing or unique key that the deterministic splice never performed; the gate now refuses when a justified-replaced original survives in the splice. Follow-up: only the first dropping gap after the leading run is judged.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #34 is closed with a comment.
