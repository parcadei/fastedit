---
trdd-id: P4BE984E
title: Issue 25 append and prepend place content hermetically with normalized separator and whitespace
column: complete
status: archived
created: 2026-11-27T08:12:02+0100
updated: 2026-11-29T05:14:38+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: feature
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-27T08:12:02+0100
implementation-commits: [336a810, 92d0e4c]
---

# Issue 25 append and prepend place content hermetically with normalized separator and whitespace

## ⏵ STATE — READ THIS FIRST ON RESUME (authoritative; supersedes the body) — 2026-11-28
NEXT ACTION: none for the agent. Owner: review the Acceptance and Evidence sections below, then close issues 25, 29, 30 and 31 on GitHub. The `append` and `prepend` commands are hermetic: implemented in 336a810, tests hardened in 92d0e4c. Commit 336a810 also covers issues 29, 30 and both halves of 31 (the payload failure and the timeout message in `supervised_worker.py`); their cards are TRDD-I73E9LD0, TRDD-UR91DEJL and TRDD-1B7BDTDT. Not covered: batch-job append and prepend still go through the model echo step (TRDD-2DHO00TW, backburner); the body section Not covered lists the rest.

Source: https://github.com/Emasoft/fastedit/issues/25 (feature request plus owner correction comment).
2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The batch-job gap named above is closed by TRDD-2DHO00TW (8340e73, f66b327). GitHub issues 25, 29, 30 and 31 are closed.

## State on 2026-11-27
`fastedit append` and `prepend` exist on branch feat/create-file (commits 36de170..cd8cf00), but every placement is computed deterministically by `inference/append_plan.py` and `boundary_edit._expected_insert` (separator, final newline, EOL, trailing-whitespace strip, Markdown list indent), and `boundary_validation.validate_insertion` accepts a model candidate only when it equals original + expected insertion byte for byte. ✓ VERIFIED by reading `boundary_edit.py`, `boundary_merge.py`, `boundary_validation.py`. The model therefore adds no information: it can only reproduce the bytes already known, or fail (#29, #30, #31).

## Decision (2026-11-27)
Append and prepend splice the validated expected insertion directly, with zero model tokens. The issue body allows this: "A hermetic fast path is welcome as an optimization, but only when it gives the same guarantees." It gives exactly the same output, because it is the only output the model path could ever have had accepted. Kept unchanged: planner refusals, payload normalization, `_validate_boundary_syntax` (relative parse and unclosed-fence gate), backup and undo, per-file lock, file mode, `--as-last-member` (JSON, Python main guard) and `--after-prologue` opt-ins. This reverses the issue wording "performed by the merge model"; the final report must say so.
Fence gate: whole-file and format-declared (`lang_attributes` trait `md_fence_unclosed`, fragment=False). A Markdown file that ends inside an open fence refuses an append; `.txt`, `.py` and other formats with no spec row, and the >8 MiB `.txt/.log` streaming path, have no fence check (a fence carries no meaning there).

## Not covered (stated honestly)
YAML/TOML enclosing-block indentation inference and JSON key/value vs element signalling stay as the planner implements them today; no model placement is added.

## Acceptance
- [x] `printf "# Notes\n\n- one\n" > probe.md; fastedit append probe.md --content "- two"` gives `# Notes\n\n- one\n- two\n`, exit 0, 0 model tokens.
- [x] `fastedit undo probe.md` restores the original bytes; `fastedit diff` shows only the added line.
- [x] append/prepend need no installed model.
- [x] Tests added for the hermetic path; existing append_plan/boundary tests pass.

## Approval log

- 2026-11-27T08:12:02+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:14:38+0100 — COMPLETE by main-agent@fastedit. shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main).

## Evidence

- 2026-11-28: on a scratch copy of the acceptance probe (`# Notes\n\n- one\n`), `fastedit append probe.md --content "- two"` exited 0 with 0 tokens; `fastedit diff` showed only `+- two`; `fastedit undo` exited 0 and `cmp` against the saved original matched byte for byte.

## Closing evidence

- 2026-11-29: shipped in fastedit 0.6.0 (tag v0.6.0) and 0.6.1 (tag v0.6.1, febff44, branch main). The default tier passed at febff44. GitHub issue 25 is closed with a comment.
