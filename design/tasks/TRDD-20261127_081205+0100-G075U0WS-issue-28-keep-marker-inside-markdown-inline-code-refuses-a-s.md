---
trdd-id: G075U0WS
title: Issue 28 keep-marker inside Markdown inline code refuses a section replace
column: todo
status: tasked
created: 2026-11-27T08:12:05+0100
updated: 2026-11-27T08:12:05+0100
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
---

# Issue 28 keep-marker inside Markdown inline code refuses a section replace

Source: https://github.com/Emasoft/fastedit/issues/28

## Symptom
`fastedit edit k.md --replace Note` refuses when the snippet prose mentions the keep-marker inside inline code (`` `// ... existing code ...` ``).

## Root cause
✓ VERIFIED: `inference/text_match.snippet_has_keep_marker` scans every snippet line for a `#` or `//` comment opener with no notion of the language. In Markdown neither is a line comment, and backtick spans are not quotes for its scanner, so the prose line is read as a comment carrying a marker.

## Plan
Decide mid-line markers only where the snippet language has that line-comment opener, from declared data (no `if markdown` branch, per project CLAUDE.md). Whole-line markers keep refusing (loud direction). Keep the regression that a real mid-line marker after code still refuses.

## Acceptance
- [ ] Issue reproducer replaces the section; the line ends in `new.`.
- [ ] A Python/JS snippet with `x = 1  # ... existing code ...` still refuses.

## Approval log

- 2026-11-27T08:12:05+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
