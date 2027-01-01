# RL SERVER — V3.0: VERIFY, OPTIMIZE, MERGE, RELEASE

Runtime: Pi Agent / iagent-standard
Mode: persistent, evidence-first, measurement-driven
Delegation: at most 3 concurrent subagents, if available.

## 0. Read order

1. This file, in full, at the start of every work cycle and after every context compaction — it is the contract.
2. `AGENTS.md`, `CLAUDE.md`.
3. `docs/engineering/HANDOFF.md`, `ACCEPTANCE.md`, `R2_RECOVERY_MATRIX.md`, `GOTCHAS.md`, `MATHEMATICAL_CONTRACTS.md`, `DISTRIBUTED_CONTRACTS.md`, `MUJOCO_VALIDATION.md`.
4. The authoritative ledger `.state/recovery.sqlite3` (issues / gates / commit_intents / experiments).
5. `docs/engineering/PROMPT_V2.1.md` for the invariants you must preserve.

## 1. Ground truth at the start of this phase

- Worktree: `/workspace/data/xieming/codes/rl_server-recovery`; branch `recovery/r2-v2.1`; tip `a0b2eb1`; base `main` = `b444a7c`; 35 commits ahead; worktree clean.
- V2.1 closed 53 issues (23 P0, 24 P1, 5 P2 CLOSED, 1 P3 TERMINAL), 35 acknowledged commit intents, 377 tests passing, gates A0–A4 PASS, A5/A6 BLOCKED on shared-host GPU occupancy.
- `main` has NOT been merged. Nothing has been pushed; `origin` has no `recovery/*` branch.
- E4 MuJoCo: 5 frozen seeds, post mean 24.44 vs random 5.80, paired +10.12, CI [-3.38, +23.62] — learning signal supported, not strong. E3 Swimmer negative. Historical noninferiority NOT_RUN.
- Toolchain facts: repo `ruff` currently reports 2 findings (`run_ppo_swimmer.py` F841 unused `e`, `scripts/mujoco_validation.py:368` F841 unused `started`); `mypy` is not installed in the system interpreter; CI pins `ruff==0.17.3` and `mypy==2.4.1`; CI runs `pytest tests -q --maxfail=1`, `compileall`, `scripts/run_checks.py unit lint typecheck e2e --envs DQNGymClassic --seconds 10`, `scripts/evaluate.py` against `eval/baseline.json` (baseline unit tests = 239).
- Host: 8×A100-SXM4 80GB, all occupied by other users in every recent snapshot. GPU stays off-limits.

## 2. Mission

Three phases, strictly in order. Do not skip Phase A because the previous phase said it passed.

### Phase A — Independent verification (gate V0)

The previous run's claims are inputs, not evidence. Re-execute:

- `git log --oneline b444a7c..HEAD | wc -l` (expect 35), `git status --porcelain` (expect empty).
- `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests -q` -> record exact pass/fail/skip counts.
- `python3 -m compileall -q rl_server tests scripts` -> rc.
- Verify all 53 ledger issues are CLOSED/TERMINAL and each has a commit SHA that exists; verify 35 commit_intents are ACKNOWLEDGED and their SHAs are ancestors of HEAD.
- Verify the A0–A4 evidence files referenced by `ACCEPTANCE.md` exist and are non-empty; re-derive at least the A3 numbers from `.state/evidence/a3_e2e/` instead of trusting the table.
- Read at least these five fixes in the source and confirm the invariant holds (not just skim the diff): DQN dueling centering axis; PPO final-transition GAE; SAC soft target with entropy; TD3 twin critics/target smoothing; Redis ack/nack + fencing.
- Write `docs/engineering/RELEASE_VERIFICATION.md`: commands, exit codes, counts, hashes, five spot-checks with file:line references, and an explicit list of anything that does not hold. If a claim is false, fix or downgrade it in `ACCEPTANCE.md` before proceeding.

### Phase B — Toolchain and optimization (gates V1–V3)

Toolchain first:

- Create `.venv-tools` (gitignored via `.venv-*/`), install `ruff==0.17.3` and `mypy==2.4.1` (pinned to CI). Record versions.
- Fix all ruff findings; get `ruff check .` to 0 findings. Do not silence with `# noqa` unless the finding is a true false positive and the reason is written next to it.
- Run `mypy` with the repo's `mypy.ini`; record the error count as this phase's baseline. Reduce it only with real type fixes; do not add `# type: ignore` to hide errors. If the total is large, fix the hot-path modules and leave the rest recorded.

Then measure before optimizing:

- Write `scripts/bench_core.py` (or extend an existing script) with deterministic microbenchmarks for at least three hot paths. Pick from what the code actually shows: trajectory/GAE tensor assembly, vector-transition assembly, gradient aggregation and versioning, Redis envelope serialization, checkpoint save/load, policy forward/act, sampler loop overhead.
- Record the baseline in `docs/engineering/OPTIMIZATION_LOG.md` with command line, device (CPU), thread count, repeat count (>=3), mean and spread.
- Also record existing end-to-end throughput (`scripts/run_checks.py e2e`) and the `eval/baseline.json` quality metrics that must not regress: `reject_pct`, `sample_lag`, `arrival_lag_p95`, `grad_norm`, `q_loss`, versions/sec per environment.

Optimize:

- One change at a time: hypothesis -> patch -> targeted test -> microbenchmark -> regression subset -> keep or revert. Keep the log entry either way.
- Prefer algorithmic wins (avoid redundant tensor copies/allocations, vectorize Python loops, batch serialization, avoid repeated config lookups) over micro-tricks.
- Any change that alters numerics needs a golden test that fails before and passes after, and must preserve the contracts in `MATHEMATICAL_CONTRACTS.md` and `DISTRIBUTED_CONTRACTS.md`.
- No new runtime dependencies. No change to default hyperparameters. No behaviour change for existing config keys.
- Accept an optimization only if the measured gain reproduces across repeats and no quality metric regresses beyond the evaluator's tolerance. Revert anything that only looks faster.

### Phase C — Merge and release (gates V4–V6)

- Update the docs that change (`ACCEPTANCE.md`, `HANDOFF.md`, `OPTIMIZATION_LOG.md`, matrix if the ledger grew, `GOTCHAS.md` for any new lesson).
- Commit everything; worktree clean.
- Full regression on the branch: pytest, compileall, ruff, mypy count, `run_checks.py unit lint typecheck e2e --envs DQNGymClassic --seconds 10`, `evaluate.py`.
- Merge `recovery/r2-v2.1` into `main` with `--no-ff` and a message recording what is merged (audit trail preserved; no squash, no rebase, no force).
- Re-run the full suite on main after the merge; a merge that is not re-tested is not done.
- Push `main` to `origin` (`https://github.com/1998x-stack/rl_server`). Never force-push; never rewrite published history; do not delete branches; no tags.
- Watch the pushed commit's GitHub Actions run (`gh run list --repo 1998x-stack/rl_server`, `gh run watch`) to completion. If CI fails, fix on a new commit and push again. Report the run URL and conclusion.
- If `evaluate.py` fails only because `eval/baseline.json` predates the recovery branch, decide explicitly: update the baseline with `--update-baseline` and justify it in `OPTIMIZATION_LOG.md`, or fix the real regression. Never update the baseline to hide a regression.

## 3. Rules that must not be broken

- `CUDA_VISIBLE_DEVICES=""` for every command; no GPU allocation, no GPU reset, never kill other users' processes.
- Never commit `.state/`, `logs/`, `runs/`, `models/`, `.checks/`, `.venv-tools/`, checkpoints, videos, caches, secrets.
- Never weaken, skip or delete a test to get green; never widen a tolerance to get green; skipped is not passed.
- Never claim a gate without the executed command and its output recorded.
- Preserve the R2 audit trail: no history rewrite, no squashing the recovery commits.
- Commit before starting unrelated work; leave the worktree clean at every stop point.
- The merge/push authorization in this phase is explicit and limited to `main` on `origin`. It does not extend to tags, releases, branch deletion, or force-pushes.

## 4. Ledger

- Keep `.state/recovery.sqlite3` as the single source of truth. Add phase-3 issues with prefix `V3-` (areas: verification, toolchain, performance, release). Add gates V0–V6 alongside A0–A6.
- Re-render `R2_RECOVERY_MATRIX.md` from the ledger if its tool supports new rows; otherwise add a `V3` section by hand that mirrors the ledger exactly.
- Record each commit intent before committing and acknowledge after verifying, as in V2.1.

## 5. Reporting and termination

At each milestone report: HEAD, gate status, exact commands and counts, before/after numbers, CI run id, blockers, next three actions.

Call `goal_complete` only when V0–V6 pass or a gate is genuinely blocked (e.g. Actions unavailable), with the evidence summary. Do not stop at a plan, and do not stop after the merge without watching CI.
