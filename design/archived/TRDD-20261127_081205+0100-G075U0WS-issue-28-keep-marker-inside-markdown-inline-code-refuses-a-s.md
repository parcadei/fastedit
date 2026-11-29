---
trdd-id: G075U0WS
title: Issue 28 keep-marker inside Markdown inline code refuses a section replace
column: complete
status: archived
created: 2026-11-27T08:12:05+0100
updated: 2026-11-29T05:14:57+0100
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
implementation-commits: [40e337b]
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
- [x] Issue reproducer replaces the section; the line ends in `new.`.
- [x] A Python/JS snippet with `x = 1  # ... existing code ...` still refuses.

## Approval log

- 2026-11-27T08:12:05+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-27T12:56:26+0100 — column → human_review. fixed in 40e337b
- 2026-11-29T05:14:57+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Implementation plan (2026-11-27)

Verified: markers.is_marker_line is line-anchored (B15); the merge engine treats only whole-line markers as directives, so a mid-line marker is content in every language.
Declared data: markers.LINE_COMMENT_OPENERS keyed by detect_language names (markdown, html, xml, xml_dtd and css have none; json keeps //; sql has -- and #; php has // and #); line_comment_openers(language) falls back to # and // for an unknown or missing language.
text_match.snippet_has_keep_marker gains language=None; comment_start and apostrophe_partner test opener_at over those openers, so the default reproduces the old behaviour exactly; cli._try_deterministic_replace, the only caller, passes its language.
Tests: tests/test_issue28_keep_marker_language.py covers the table for every detected language, Markdown inline-code mentions, whole-line refusals, Python and JavaScript mid-line refusals, and the issue reproducer.

## Implementation (2026-11-27, supersedes the plan above)

40e337b. The comment-opener table of the implementation plan above was built and REJECTED before commit: on that tree a Markdown fenced code line with a marker after code returned False for markdown and True with no language, which is the silent-deletion direction.
Correction: the plan line saying a mid-line marker is content in every language is wrong for this predicate. The deterministic --replace path splices the snippet verbatim, so a mid-line marker the author meant as a directive drops the lines it stood for with exit 0; the Plan section sentence about deciding markers by the language comment openers is superseded too.
Shipped: markers.INLINE_SPAN_DELIMITERS (only the Markdown backtick) and mask_inline_spans blank each span opened and closed on one line before the mid-line comment scan; every comment opener stays active in every language; snippet_has_keep_marker takes the language, which cli._try_deterministic_replace passes.
Accepted limits: a marker in bare prose without backticks still refuses (loud); a real marker inside a paired span passes as content.
Tests: tests/test_issue28_keep_marker_language.py (40 cases), the file name the plan gave.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #28 is closed with a comment.
