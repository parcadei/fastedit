---
trdd-id: 1CBF6AFC
title: Release 0.6.0 as an independent fork installed from main
column: complete
status: archived
created: 2026-11-29T04:05:29+0100
updated: 2026-11-29T05:16:57+0100
current-owner: main-agent@fastedit
created-by: main-agent@fastedit
task-type: infra
min-approval-requirement: none
assignee: main-agent@fastedit
mandate: true
mandated-by: none
approved: true
approval-judge: main-agent@fastedit
approval-datetime: 2026-11-29T04:05:29+0100
implementation-commits: [ba8c9c7, 7ccbe4f, 5954dc8, 215f7c0, 75a61c8, 2c889dd, febff44]
---

# Release 0.6.0 as an independent fork installed from main

## Goal

Owner /goal, 2026-11-29 (verbatim): "complete all TRDDs, fìx all open issues on github, update the skills files, verify the install functionality and make it easier and more automated, update the readme to make it clear that this is an independent fork not installable from PiPy but only from tħe github repo with the remote install script, deploy the new version on my computer after pushing on Emasoft/fastedit, verify that the updated skill files were correctly installed by the remote install script."

This card covers the release half of that goal: distribution, install, docs, version, push and deploy. The code fixes have their own cards.

## Plan (one commit per group)

1. Release check: `src/fastedit/update_check.py` reads `version` from `pyproject.toml` on the fork main branch, not PyPI (PyPI `fastedits` is upstream). The cache records its source URL, so an entry cached from PyPI by 0.5.0 is ignored. The notice, `fastedit doctor` and the MCP docstring name the installer one-liner. New `tests/test_update_check.py` uses a local HTTP server.
2. Installer `scripts/install-dev.sh`: the installable branch and the managed-clone default become `main`. The stale-main notes go. The postflight and `--check` compare `~/.claude/skills/fastedit/SKILL.md` with the source byte for byte and report NOT CURRENT on a difference. Usage text loses the wrong model size. `tests/test_install_dev_script.py` follows.
3. Docs: README independent-fork banner and install section; `skills/fastedit/SKILL.md` install section and model size; CONTRIBUTING; `cli_help.py` hints; removed `job plan` model flags.
4. Version 0.6.0: `pyproject.toml`, `uv.lock`, CHANGELOG.
5. Full default test tier and the llm tier, then push `feat/create-file` and fast-forward `main` to it; tag `v0.6.0`.
6. Deploy on this machine with the curl one-liner, run from a downloaded copy that matches the pushed script, in a clean environment. Verify the uv-tool binary, its version, and a byte comparison of the installed SKILL.md with the pushed one.

## Measured facts (2026-11-29)

- `npx --yes skills add <dir> -g -a claude-code -y` overwrites an older `~/.claude/skills/fastedit/SKILL.md` with a byte-identical copy of the source (sandbox HOME seeded with stale copies). It does not touch `~/.agents/skills/fastedit/`.
- `origin/main` is an ancestor of `feat/create-file` (148 commits behind). The default-branch rulesets block only deletion. HEAD has no `.github/workflows`, so a push to `main` or a `v*` tag triggers nothing.
- The mlx-8bit model cache measures 1.8 GB.

## Approval log

- 2026-11-29T04:05:29+0100 — MANDATE issued by main-agent@fastedit (min-approval-requirement: none). Pre-approved: issuer authority >= required approver. No approval request was sent.
- 2026-11-29T05:16:57+0100 — COMPLETE by main-agent@fastedit. released as 0.6.0 and 0.6.1 and deployed.

## Acceptance

- [x] fastedit checks for releases against the fork's main, not PyPI (ba8c9c7).
- [x] The installer installs from main and verifies the agent skill byte for byte (7ccbe4f, 5954dc8, 2c889dd).
- [x] README, the skill, CONTRIBUTING and --help say the fork installs only from GitHub with the installer (215f7c0).
- [x] Released, pushed and deployed on this machine with the skill verified (v0.6.0 at 0691f78, v0.6.1 at febff44).

## Closing evidence

- 2026-11-29: tests at febff44: default tier 3211 passed, 41 skipped; llm tier at 75a61c8: 28 passed, 35 stress tests skipped (they need FASTEDIT_RUN_STRESS=1).
- 2026-11-29: deploy on this machine: the raw main scripts/install-dev.sh, byte-identical to febff44, piped into bash from an empty folder with a clean environment. Installer exit 0; managed clone ~/.fastedit/src at febff44 on main; uv receipt editable = ~/.fastedit/src with mlx, mcp, all-grammars; ~/.local/bin/fastedit --version prints 0.6.1; the installer printed 'agent skill: installed (claude-code, global), identical to'; ~/.claude/skills/fastedit/SKILL.md is byte-identical to febff44:skills/fastedit/SKILL.md; fastedit doctor exits 0 with tldr on PATH.
- 2026-11-29: found on the way and fixed: a piped run printed 'BASH_SOURCE[0]: unbound variable' (5954dc8); the postflight's skills listing timed out with 894 global skills and called an identical skill NOT FOUND (2c889dd, released as 0.6.1). GitHub issues 25 to 40 are closed with comments.
- 2026-11-29: not done: ~/.agents/skills/fastedit/SKILL.md is an older copy that the installer does not target; it was left untouched.
