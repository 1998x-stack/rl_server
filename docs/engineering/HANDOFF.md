# Recovery Handoff

## V3.0 release phase state (latest)

- Worktree: `/workspace/data/xieming/codes/rl_server-recovery`
- Branch: `recovery/r2-v2.1` (V2.1 commits + V3.0 verification, toolchain, optimization, release docs)
- V3.0 contract: `docs/engineering/PROMPT_V3.0.md`
- Verification: `docs/engineering/RELEASE_VERIFICATION.md` (V0 PASS)
- Toolchain: `.venv-tools` pinned `ruff==0.17.3`, `mypy==2.4.1`; `ruff check .` 0 findings;
  `mypy` baseline 15 real errors (after `explicit_package_bases`) reduced to 0 with real annotations
  (no `type: ignore`) — V1/V2 PASS
- Optimization: `docs/engineering/OPTIMIZATION_LOG.md`; `scripts/bench_core.py` (9 CPU hot paths,
  5 repeats); 4 kept measured wins: trajectory_v3 GAE 3.08x, PPO GAE 2.66x, replay sampling 2.14x,
  atomic update 1.81x; same-host e2e DQNGymClassic 54->64 versions / 5.78->6.75 ver/s (+16.8%),
  no quality regression vs `eval/baseline.json` — V3 PASS
- Branch regression: pytest **382 passed**, compileall rc0, ruff 0, mypy 0,
  `run_checks.py unit lint typecheck e2e --envs DQNGymClassic --seconds 10` all pass,
  `evaluate.py` overall pass 29/29 checks 0 warn — V4 PASS
  (evidence `.state/evidence/v3/branch_run1/`)
- Ledger: `.state/recovery.sqlite3` includes 12 V3-* issues and gates V0–V6
- V5 merge to `main`: PASS — merged `--no-ff` at merge commit `47c503d`
  (first parent `b444a7c`); post-merge full suite on `main` passed
  (pytest 382, compileall/ruff/mypy 0, run_checks pass, evaluate 29/29)
- V6 push/CI: PASS — main pushed fast-forward to `origin` (commits
  `a1bff0d`, `54e8a00`; no force-push); GitHub Actions `python-regression` run
  `53185299337` completed **success** in 3m20s
  (https://github.com/1998x-stack/rl_server/actions/runs/53185299337)
- Release complete: V0–V6 PASS; CI failure/fix trail (run `53184003678` 12
  dependency-visible mypy errors, run `53184853624` 2 redundant casts) fixed in
  `a1bff0d` and `54e8a00`; final local regression on main in
  `.state/evidence/v3/main_fix/` (pytest 382 passed, evaluate 29/29)

### Next actions (V3.0)

1. Release complete; no pending V3.0 actions. V2.1 A5/A6 remain blocked on shared-host GPU ownership/capacity.
2. If further work resumes, re-read PROMPT_V3.0.md, ledger, and this handoff; keep CI green on main.

## V2.1 historical handoff

## Current state (2027-01-01T17:00Z)

- Worktree: `/workspace/data/xieming/codes/rl_server-recovery`
- Branch: `recovery/r2-v2.1` (never merged to main, never force-pushed, baseline `649aade9...` untouched)
- HEAD: latest commit on `recovery/r2-v2.1` (see `git log --oneline b444a7c..HEAD`; 34 commits of R2 fixes 001-053 + validation docs/tooling)
- Authoritative ledger: `.state/recovery.sqlite3` (schema v1, WAL, FK on, 53/53 issues CLOSED/TERMINAL, all commit intents acknowledged)
- Derived status: `.state/status.json`; locks `.state/locks/ledger.lock`
- Evidence: `.state/evidence/` (baseline, R2 archive, reproduction, A1/A2 tests, A3 E2E, MuJoCo E0-E4, GPU occupancy snapshot)
- Runs: `runs/` and `models/` ignored artifacts; compact manifests/results copied into `.state/evidence/`
- Matrix: `docs/engineering/R2_RECOVERY_MATRIX.md` (re-rendered from ledger)
- Gotchas: `docs/engineering/GOTCHAS.md` (GOTCHA-001..023)
- Contracts: `MATHEMATICAL_CONTRACTS.md`, `DISTRIBUTED_CONTRACTS.md`
- Acceptance: `ACCEPTANCE.md`; MuJoCo preregistration/results: `MUJOCO_VALIDATION.md`

## Gate status (executed evidence only)

- A0 Provenance: PASS
- A1 Mathematics: PASS (147 golden/math tests; full suite 377 passed)
- A2 Reliability: PASS (82 reliability/fault tests; full suite 377 passed)
- A3 E2E: PASS (DQNGymClassic CPU: 259 versions, clean shutdown exit 0, checker version 259 episodes=2)
- A4 Science: PASS (preregistered CPU MuJoCo E0/E1 all 5 envs, E2 diagnostics,
  E3b 3 dev seeds PASS learning signal, E4 5 frozen seeds PASS promotion criterion
  with CI caveat; Swimmer E3 negative/INCONCLUSIVE reported; historical compare NOT_RUN)
- A5 GPU: BLOCKED (all 8 shared A100 GPUs occupied by other users, 6.7–57.1 GiB;
  no owned device; code-level device/dtype fixes validated on CPU/meta only)
- A6 Scale: BLOCKED (multi-GPU/scale/endurance not admitted on shared host)

## Safety / cleanup

- All recovery commands used `CUDA_VISIBLE_DEVICES=""`; no GPU allocations, no GPU resets,
  no unrelated processes killed, no shared Redis used (fakeredis/in-process only).
- `.state/`, logs, checkpoints, models, runs, caches excluded from Git; worktree clean.
- No secrets committed; pre-existing `eval/` baseline untouched.

## Restart procedure

1. Re-read `docs/engineering/PROMPT_V2.1.md`, `AGENTS.md`, `CLAUDE.md`, this handoff, and `R2_RECOVERY_MATRIX.md`.
2. Inspect `git status`, `git log -5`, and query `.state/recovery.sqlite3` (issues, gates,
   commit_intents, experiments). Adopt matching commits; never duplicate acknowledged intents.
3. Verify fresh environment/GPU occupancy before any experiment; re-run full pytest if host changed.
4. Resume only blocked gates if GPU ownership/capacity is explicitly granted:
   - A5: rerun actual CUDA device/dtype checks under cooperative UUID lease after 60s observation,
     <=4 GiB allocation, >=8 GiB reserve, preallocation recheck.
   - A6: staged scale 1->2->4->8 GPUs + 15 min/1h endurance after A5 passes.
   - Optional E5 endurance/recovery on CPU/owned resources.

## Remaining work / blockers

- A5 actual GPU checks blocked by shared-host GPU occupancy/ownership uncertainty.
- A6 scale and E5 endurance blocked behind A5 / not justified without owned GPU budget.
- Historical noninferiority MuJoCo comparison INCONCLUSIVE/NOT_RUN due no matched historical data.
