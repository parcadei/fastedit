---
trdd-id: BSP35SC4
title: Issue 36 follow-up remaining splitlines sites
column: complete
status: archived
created: 2026-11-27T11:43:59+0100
updated: 2026-11-29T05:14:31+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: bugfix
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T11:43:59+0100
implementation-commits: [63932ac]
---

# Issue 36 follow-up remaining splitlines sites

## Approval log

- 2026-11-27T11:43:59+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:14:31+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Site classification (2026-11-27)

Source: tldr references splitlines src/fastedit -n 1000 listed 88 references on the 2026-11-27 tree just before commit 5c0dc5f (line numbers below are from that tree); the default limit of 20 had hidden most of them from the first sweep.
Fixed in 5001b2e (line-addressed, read): the cli, chunked_merge, chunk_locator, caller_safety:404, rename, ast_utils:262, tail_target:32, move_to_file, data_gen ast_analyzer:1319, MCP diff and undo views and boundary_edit _payload_lines sites named in that commit.
Fixed in 84fe46e (line-addressed, read; existing tests pass, and split_csv_rows has no U+2028 test of its own, see the test gap below): symbols.py delete_symbol and move_symbol original_lines; split_join split_by_lines, split_csv_rows and split_markdown_headings.
Not file text, keeps splitlines (read from the call line): batch_execute:70 and batch_recovery:46 journals, file_lock:241, resource_hub:424, data_gen ast_analyzer:1063 stderr, cli:3509 subprocess stream; bytes.splitlines (LF and CR only) in append_plan:103 and 220 and split_join join_csv_chunks.
Per-line content checks with no row addressing, keep splitlines (read): caller_safety:244, append_plan:341, text_match:483.
Deferred although line-addressed (read): explicit_repair:22, 23, 47, 48; lang_attributes:268 and 831; text_heuristics:183 (trait line counts); batch_plan:163 and 246 diff previews, display-only like cmd_diff, which 5001b2e did switch.
Snippet or extracted file-span text, classified as not file-addressed by INFERENCE ONLY (not read one by one; several split ORIGINAL file spans, e.g. original_func at chunked_merge 521 and 662, text_match 111, 271 and 1199, cli 929, and span_text at cli 1108): cli 572, 605, 929, 932, 961, 1102, 1108, 1109; ast_utils:829; chunk_locator 158, 277, 645; chunked_merge 145, 318, 521, 524, 662, 665, 687, 790, 1095, 2151, 2531, 3038, 3392, 3472, 3753, 3802, 3868; indent 165, 173, 185, 210, 234, 279, 294, 295; markers 198, 207, 209; snippet_analysis 125, 392, 414, 486, 513, 787; tail_target:29; text_match 111, 120, 271, 274, 1199, 1200.
Risk in the inferred group: a line looked up by a tree-sitter row (tail_target:29 indexes the snippet by first_line; snippet_analysis:414 passes a line count to the AST extractor) misaligns when that text holds U+2028; every site in the group needs a read before this card closes.
Comment or docstring mentions only, no code: chunked_merge:2891, split_join:56, 103 and 108, text_heuristics:30 and 32.
Test gap: split_csv_rows was switched in 84fe46e without a dedicated U+2028 test (delete, move, split_by_lines and split_markdown_headings have one).

## Acceptance

- [x] Every site that splits file or snippet text uses the CR/LF line model, and the remaining str.splitlines() calls are pinned by a test (63932ac).

## Closing evidence

- 2026-11-29: 63932ac converted every remaining site that splits file or snippet text to split_join.split_lines or split_lines_keepends (67 rewrites in 15 files). The str.splitlines() calls left read machine-written text; tests/test_issue36_splitlines_sites.py pins that list and replays a U+2028 replace on the deterministic path. The default tier passed at febff44.
