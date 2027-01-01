Execute RL SERVER — V3.0 RELEASE: VERIFY, OPTIMIZE, MERGE AND PUSH. The authoritative contract for this phase is docs/engineering/PROMPT_V3.0.md — read it in full at the start of every cycle and after every compaction. Also read AGENTS.md, CLAUDE.md, docs/engineering/HANDOFF.md, ACCEPTANCE.md, R2_RECOVERY_MATRIX.md, GOTCHAS.md and the ledger .state/recovery.sqlite3.

State: branch recovery/r2-v2.1 at a0b2eb1, 35 commits ahead of main b444a7c, worktree clean, 53 issues closed, 377 tests passing, gates A0–A4 PASS, A5/A6 BLOCKED. main is NOT merged, nothing pushed yet. This phase explicitly authorizes merging recovery/r2-v2.1 into main and pushing main to origin https://github.com/1998x-stack/rl_server — never force-push, never rewrite history.

Do, in order:
A. Independently verify the branch and its evidence (never inherit an unverified PASS) and write docs/engineering/RELEASE_VERIFICATION.md.
B. Real toolchain: pinned ruff 0.17.3 and mypy 2.4.1 in .venv-tools; fix the 2 current ruff findings; record mypy baseline and reduce it without semantics changes.
C. Systematic optimization with measured before/after numbers (benchmark script under scripts/, >=3 repeats, CPU only, CUDA_VISIBLE_DEVICES=""), no quality regression against eval/baseline.json, every change logged in docs/engineering/OPTIMIZATION_LOG.md, revert what does not measure.
D. Full regression: pytest (377+), compileall, ruff, run_checks.py unit lint typecheck e2e, evaluate.py.
E. Merge recovery/r2-v2.1 into main with --no-ff, re-run the full suite on main, push main, then watch the GitHub Actions python-regression run to completion; fix and push again if CI fails.
F. Report gates V0–V6 with executed evidence. Call goal_complete only when V0–V6 pass or a gate is genuinely blocked.
