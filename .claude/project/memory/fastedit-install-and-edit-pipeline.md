---
name: fastedit-install-and-edit-pipeline
description: "how do I install fastedit / pip install fastedits fails, not on PyPI / install-dev.sh curl one-liner / how does fastedit update itself / update check says a new version / managed clone ~/.fastedit/src / agent skill reported NOT FOUND after install / installer hangs on skills list / append fails one byte short / Boundary merge failed on append / does append call the model / --lines count differs from grep / U+2028 counted as a line break / merge rejected as a new parse error / body-less header at end of file / release tag cannot be moved"
ocd: 2026-11-29
lmd: 2026-11-29
publish-globally: false
metadata:
  node_type: memory
  type: reference
  tier: component
---

# fastedit-install-and-edit-pipeline


^ATOM-I7NA-QPIP [desc: "fastedit installs only from GitHub main via scripts/install-dev.sh; update_check reads main's pyproject.toml; the skill is verified by bytes, not by a skills listing", keywords: install_fastedit not_on_pypi pip_install_fastedits install-dev.sh curl_install_one-liner update_check RELEASE_URL INSTALL_COMMAND managed_clone skill_NOT_FOUND npx_skills_add SKILL.md_byte_check release_tag_immutable uv_tool_install_editable, type: reference, trdd: TRDD-1CBF6AFC, ocd: 2026-11-29, lmd: 2026-11-29]

fastedit (package `fastedits`, the Emasoft fork) is not on PyPI. It installs only from GitHub with `curl -fsSL https://raw.githubusercontent.com/Emasoft/fastedit/main/scripts/install-dev.sh | bash`. `scripts/install-dev.sh` clones or updates a managed clone at `~/.fastedit/src` on branch `main` and runs `uv tool install --force --editable '<clone>[mlx,mcp,all-grammars]'`, so the deployed binary follows `main`. It installs the agent skill with `npx skills add <clone>/skills/fastedit -g -a claude-code -y` and checks `~/.claude/skills/fastedit/SKILL.md` byte for byte against the clone's copy. It does not call `npx skills list`: in 0.6.0 that listing could run past its timeout on a machine with many global skills and report a false NOT FOUND, fixed in 0.6.1 (2c889dd). `src/fastedit/update_check.py` reads the latest version from main's pyproject.toml (`RELEASE_URL`, parsed with tomllib) and its notice prints `INSTALL_COMMAND`, the same one-liner; `cli_help.py` and the README say the same. Release tags `v*.*.*` cannot be moved on GitHub, so a fix after a tag ships as a new patch version. `skills/fastedit/SKILL.md` and `src/fastedit/skill/SKILL.md` are kept identical.


^ATOM-CXJT-M00L [desc: "append and prepend splice planned bytes with no model call; the boundary model stack was removed as dead code", keywords: append_fails prepend boundary_merge_failed hermetic_splice no_model_call batch_append batch_plan boundary_model_removed supervised_worker_removed one_byte_short fenced_code_block_append 2_KB_payload, type: reference, trdd: TRDD-2DHO00TW, ocd: 2026-11-29, lmd: 2026-11-29]

`append` and `prepend` splice the planned bytes hermetically, with no model call (336a810, `inference/boundary_edit.py`), and batch jobs plan them the same way in `batch_plan.py` (8340e73). That fix closed issues 25, 29, 30 and 31: append failing one byte short on multi-byte Markdown, on files with a fenced code block, and on a 2 KB payload. The old boundary model stack (`inference/boundary_model.py`, boundary_merge, boundary_transport and `inference/supervised_worker.py`) was removed as dead code in f66b327. Keep append and prepend free of any model step.


^ATOM-N0K1-TVVZ [desc: "line-addressed edits split only on CRLF, LF and bare CR via split_join.split_lines, never str.splitlines", keywords: splitlines U+2028 line_separator lines_mode_off_by_one --lines_count_differs_from_grep split_lines split_lines_keepends split_join form_feed_line_break unicode_line_break CRLF, type: reference, trdd: TRDD-BSP35SC4, ocd: 2026-11-29, lmd: 2026-11-29]

Line-addressed operations split text with `split_join.split_lines` and `split_lines_keepends`: only CRLF, LF and a bare CR end a line. `str.splitlines()` also breaks on U+2028, U+2029, U+0085, FF, VT and FS, so `--lines A:B` used to count lines differently from grep (issue 36). The shared splitter is used in every line-addressed view in `cli.py`, mcp and inference (5001b2e, 84fe46e), and in 15 more src files since 63932ac. `tests/test_issue36_splitlines_sites.py` pins the `str.splitlines()` calls that remain on purpose, because they read machine-written text.


^ATOM-HR7S-6DS0 [desc: "the parse gate flags an end-of-file body-less Python header once, so merged_is_acceptable no longer rejects a clean merge", keywords: parse_gate merge_rejected new_parse_error body-less_header end_of_file_header INDENT_trait merged_is_acceptable colon_suite ENDMARKER issue_40 validation_retries, type: reference, trdd: TRDD-VSR9BOMN, ocd: 2026-11-29, lmd: 2026-11-29]

`data_gen/ast_analyzer.py::_colon_suite_opener_violations` flags a body-less Python compound header (for example `if x:` with no body) exactly once, also when it is the last statement of the file: the ENDMARKER branch no longer flags it, and the check after the token loop is the single end-of-file judge (073c291). `inference/chunked_merge.py::merged_is_acceptable` compares parse traits as a multiset of (kind, containing line), so the doubled trait made a merge that added no defect look like it added a parse error, and the model-merge battery rejected it (issue 40). Tests: `tests/test_issue40_colon_suite_end_of_file_trait.py`.

## Notes and lessons learned
