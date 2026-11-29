---
trdd-id: VSR9BOMN
title: issue 40 parse gate counts an end-of-file body-less header twice
column: complete
status: archived
created: 2026-11-28T05:58:48+0100
updated: 2026-11-29T05:27:39+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-28T05:58:48+0100
implementation-commits: [073c291, 905d371, 278f85d]
---

# issue 40 parse gate counts an end-of-file body-less header twice

GitHub issue: https://github.com/Emasoft/fastedit/issues/40

## Problem
_colon_suite_opener_violations (src/fastedit/data_gen/ast_analyzer.py) flags a body-less Python compound-statement header twice when it is the last statement of the file: the ENDMARKER branch flags it without clearing open_header, and the check after the token loop flags it again. merged_is_acceptable (src/fastedit/inference/chunked_merge.py) matches traits as a multiset of (kind, containing line), so an original with the defect mid-file (1 trait) and a merge that leaves the header at end of file (2 traits) is judged to add one new parse error, and the model-merge battery rejects an edit that adds no defect.

## Root cause (VERIFIED 2026-11-28)
Reproduced with parse_diagnostics + merged_is_acceptable + _merge_rejection_reason on orig 'def f():\n    pass\nif x:\ny = 1\n' and merged 'def f():\n    pass\nif x:\n'. The hermetic --lines --delete path is not affected.

## Fix
Flag the end-of-file header in exactly one place: the ENDMARKER branch stops flagging, and the check after the loop is the single end-of-file judge (tokenize always ends with ENDMARKER unless it raises, and the raising path returns early).

## Acceptance
- [x] an end-of-file body-less header yields exactly one INDENT trait
- [x] a mid-file body-less header still yields exactly one INDENT trait
- [x] merged_is_acceptable accepts deleting the lines after a body-less header
- [x] a clean file still yields no trait

## Approval log

- 2026-11-28T05:58:48+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-28T06:15:15+0100 — column → human_review. fix 073c291 verified by single-file test runs; awaiting owner review
- 2026-11-29T05:27:39+0100 — COMPLETE by main-agent@fastedit. fix shipped in 0.6.0 and 0.6.1; acceptance proven by the issue 40 test file; issue 40 closed.

## Evidence

2026-11-28: fixed in 073c291. tests/test_issue40_colon_suite_end_of_file_trait.py has 5 tests; against the pre-fix code (a03a8a2) the 3 end-of-file tests fail and the 2 controls pass, after the fix 5 of 5 pass. tests/test_relative_validation.py passes 51 of 51. ruff clean; ubs 0 critical, 0 warning.
2026-11-28: 278f85d adds test_unterminated_end_of_file_header_is_one_trait, so the issue 40 test file has 6 tests and 6 of 6 pass after the fix. Against the pre-fix code (a03a8a2) the new test fails on the doubled trait: [(22, 23, 'INDENT'), (22, 23, 'INDENT')] instead of [(22, 23, 'INDENT')].

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue #40 is closed with a comment.
- 2026-11-29: tests/test_issue40_colon_suite_end_of_file_trait.py passed 6 of 6 at febff44. Box 1 is test_end_of_file_header_is_one_trait, box 2 test_mid_file_header_is_one_trait, box 3 test_moving_header_to_end_of_file_is_not_a_new_error, box 4 test_clean_file_has_no_trait. Commits 073c291, 905d371 and 278f85d are ancestors of origin/main (febff44).
