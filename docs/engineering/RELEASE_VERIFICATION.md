# V3.0 Release Verification

Independent re-execution of the V2.1 recovery claims (Phase A, gate V0) on the
host/worktree `/workspace/data/xieming/codes/rl_server-recovery` with
`CUDA_VISIBLE_DEVICES=""`. No prior PASS is inherited; every number below was
re-derived from the current worktree or from the recorded evidence files.

## A.0 State at verification time

- Branch: `recovery/r2-v2.1`
- HEAD: `46cbd5966e2568200438e269be4548c2aa8062c1`
  (`docs(release): add V3.0 verify/optimize/merge release prompt and goal objective`)
- `main`: `b444a7c19291bbe2bbe4fa5ab37a585b87f50860`
- `git log --oneline b444a7c..HEAD | wc -l` -> **36** (35 recovery commits through
  `a0b2eb1` plus the V3.0 prompt/objective docs commit `46cbd59`).
  `git log --oneline a0b2eb1..HEAD | wc -l` -> **1**.
- `git status --porcelain` -> empty (clean worktree).
- Remote: `origin = https://github.com/1998x-stack/rl_server` (no `recovery/*`
  branch on origin).

## A.1 Executed commands and results (Phase A)

| Command | Exit | Result |
| --- | --- | --- |
| `git log --oneline b444a7c..HEAD \| wc -l` | 0 | 36 commits (35 recovery + V3 prompt doc) |
| `git status --porcelain` | 0 | empty |
| `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests -q` | 0 | **377 passed in 36.40s** (0 failed, 0 skipped) |
| `python3 -m compileall -q rl_server tests scripts` | 0 | no output |
| `git hash-object docs/RL_Server_R2_Evidence.zip` | 0 | `9121a070f74d1d1d92860d091a06d5c0c9fd420d` (matches expected) |

Logs copied under `.state/evidence/v3/`:
`pytest_phaseA.log`, `compileall_phaseA.log`, `compileall_phaseA.rc`.

## A.2 Ledger reconciliation (`.state/recovery.sqlite3`)

- Issues: **53 total** -> 52 `CLOSED`, 1 `TERMINAL` (`R2-006`, P3
  `V3 truncation GAE golden regression lock`, archive probe
  `provenance=archive:probes:V3_GAE_TRUNCATION_GOLDEN`, no code change and no
  commit SHA by design). It is a terminal archive-only provenance entry, not an
  unresolved defect.
- All 52 `CLOSED` issues carry a non-empty `commit_sha` that exists as a Git
  commit and is an ancestor of HEAD (`git cat-file -e <sha>^{commit}` and
  `git merge-base --is-ancestor <sha> HEAD`).
- Commit intents: **35 total**, all `ACKNOWLEDGED`, each `committed_sha` exists
  and is an ancestor of HEAD.
- Gates A0–A4 `PASS`, A5/A6 `BLOCKED` as recorded.

Explicit discrepancies found:

1. Commit count is 36, not 35, because `46cbd59` (the V3.0 prompt/objective
   documentation commit) was added after the V2.1 handoff tip `a0b2eb1`.
2. `R2-006` is `TERMINAL` with `commit_sha = NULL`; the prompt's "each has a
   commit SHA" holds for all 52 `CLOSED` issues but intentionally not for this
   terminal archive-only item.
3. Working tree contains ignored artifacts (`.state/`, `logs/`, `runs/`,
   `models/`, `.ruff_cache/`) but `git status --porcelain` is empty.

## A.3 Evidence files referenced by `ACCEPTANCE.md`

All checked with `[ -s <path> ]`; all exist and are non-empty:

| Path | Bytes |
| --- | --- |
| `.state/evidence/baseline/environment.json` | 4594 |
| `.state/evidence/r2_archive/README.txt` | 808 |
| `.state/evidence/gpu/nvidia_smi_20270101.txt` | 3968 |
| `.state/evidence/a1_math_golden.log` | 261 (`147 passed in 28.31s`) |
| `.state/evidence/a2_reliability.log` | 179 (`82 passed in 9.46s`) |
| `.state/evidence/a3_e2e/manifest.json` | 1508 |
| `.state/evidence/a3_e2e/train.out` | 788536 |
| `.state/evidence/a3_e2e/check.out` | 745 |
| `.state/evidence/mujoco/summary.json` | 10056 |
| `.state/evidence/pytest_final.log` | 501 (`377 passed in 37.34s`) |

`sha256sum -c .state/evidence/a3_e2e/checksums.txt` -> all 5 files **OK**.

### A3 numbers re-derived from `.state/evidence/a3_e2e/`

- `train.out`: 260 `version=<n> rate=` telemetry lines covering 259 distinct
  versions `1..259` (`version=1` appears twice, no missing versions); last line
  `version=259 rate=5.48ver/s accepted=259 rejected=0 ... q_loss=0.0164 ...
  grad_norm=5.782`.
- Shutdown: `shutdown complete version=259 elapsed=50s versions_per_sec=5.19
  accepted=259 rejected=0 cold_start_rejected=1 reasons=[]` and final
  `Exit OK`; all three workers (`sampler`, `trainer`, `checker`) logged
  `graceful=True exitcode=0`.
- `check.out`: `loaded model version=259`, `start env=DQNGymClassic ...
  episodes=2`, `Checker exited episodes=2`, checkpoint files listed in
  `manifest.json` (`..._259_20270101163634925920296.td`).

## A.4 Five source spot-checks (file:line)

1. **DQN dueling centering axis** — `rl_server/algorithms/dqn/network.py:103`:
   `return value + advantage - advantage.mean(dim=-1, keepdim=True)`.
   Reduction is over the action axis per row. Locked by
   `tests/unit/test_golden_dqn.py` (`manual_per_state_centering`,
   `invariant_to_unrelated_batch_rows`, `row_mean_centering_property`).
2. **PPO final-transition GAE / truncation** — `rl_server/core/ppo_utils.py:72`
   `compute_gae_tensors`: deltas at line 93, reverse loop
   `for t in range(values.shape[0] - 1, -1, -1)` at line 95 (includes `T-1`),
   `can_continue = (~term[t] & ~trunc[t])` at line 97 severs advantage
   propagation on termination/truncation, `returns = advantages + values` at
   line 101. Used by PPO Normal (`algorithms/ppo/mujoco_normal.py:380`), Beta
   (`mujoco_beta.py:404`) and MicroRTS (`microrts.py:447`). Locked by
   `tests/unit/test_golden_ppo.py:93`.
3. **SAC soft target with entropy** —
   `rl_server/algorithms/sac/mujoco_normal.py:516` samples
   `next_actions, next_log_prob` via `get_sample_with_log_prob` (tanh Jacobian
   at lines 276-279), line 525 `soft_value = next_q - alpha * next_log_prob`,
   line 526-527 `target_q = r + gamma * (1 - terminated) * soft_value`.
   Locked by `tests/unit/test_golden_sac.py` (soft target entropy, terminal
   no-bootstrap, tanh Jacobian golden).
4. **TD3 twin critics / target smoothing** —
   `rl_server/algorithms/td3/mujoco_normal.py:176-194` `q1_value`, `q2_value`,
   `target_q1_value`, `target_q2_value`, `mu_target` (targets
   `requires_grad_(False)`); `target_policy_action` at lines 209-220 clamps
   noise and action to bounds; lines 420-424 use smoothed target action and
   `torch.min(next_q1, next_q2)`; delayed actor at line 262
   (`int(version) % delay == 0`) and Polyak updates at lines 276/280. Locked by
   `tests/unit/test_golden_td3.py`.
5. **Redis ack/nack + fencing** — `rl_server/transport/redis_cache.py:299`
   `acquire_publisher_lease`, line 370-386 fencing token/owner verification
   inside the publication WATCH transaction; `ack_receipt` line 561,
   `nack_receipt` line 576, `recover_stale` line 605. Aggregator acquires the
   lease at `rl_server/workers/grads_aggregator.py:94-96`, passes
   owner/fencing token at lines 110/339/388, fails closed on fencing rejection
   lines 348/401/405, and acks via `_ack_receipts` line 292/298. Locked by
   `tests/unit/test_golden_publisher_fencing.py` and
   `tests/unit/test_golden_redis_reliability.py`.

## A.5 Assessment

No false V2.1 claim was found that requires downgrading `ACCEPTANCE.md` gates
A0–A4. The only documentation discrepancy is the commit count (36 including the
V3 prompt commit) and the intentional `R2-006` TERMINAL no-SHA exception, both
recorded above. V2.1 evidence is independently reproducible from the worktree
and `.state/evidence/`.

## Phase B–D executed evidence (branch `recovery/r2-v2.1`)

### Toolchain (V1–V2)

- `.venv-tools` created with Python 3.10.12; pinned `ruff==0.17.3`,
  `mypy==2.4.1`. Evidence: `.state/evidence/v3/toolchain_versions.txt`.
- Ruff: fixed 2 pre-existing F841 findings (`run_ppo_swimmer.py` unused `e`,
  `scripts/mujoco_validation.py` unused `started`); `ruff check .` ->
  `All checks passed!` (0 findings, no `# noqa`). Evidence:
  `.state/evidence/v3/ruff_after_fix.log`.
- Mypy baseline: unchanged `mypy.ini` failed with 1 duplicate-module error
  (`recovery_state` vs `scripts.recovery_state`); with
  `explicit_package_bases = True` the real baseline was **15 errors in 6
  files**. All 15 were fixed with real annotations/type corrections (no
  `# type: ignore`); final `mypy` -> `Success: no issues found in 31 source
  files`. Evidence: `.state/evidence/v3/mypy_baseline_raw.log`,
  `mypy_baseline_full.log`, `mypy_after_fix.log`, `mypy_after_mypy.log`.

### Optimization (V3)

- Harness: `scripts/bench_core.py` (9 CPU-only hot paths, `torch.set_num_threads(1)`,
  5 repeats); baseline vs final in `docs/engineering/OPTIMIZATION_LOG.md`.
- Kept measured wins: `trajectory_v3_gae` 1.9089 -> 0.6197 ms (3.08x),
  `ppo_gae_tensors` 5.8617 -> 2.2016 ms (2.66x),
  `replay_sample_transitions` 0.6381 -> 0.2977 ms (2.14x),
  `optimizer_atomic_update` 1.2760 -> 0.7037 ms (1.81x).
- Same-host e2e DQNGymClassic baseline 54 versions / 5.78 ver/s -> after
  optimizations 64 versions / 6.75 ver/s (+16.8%), reject_pct 0.0, 0 errors.
- No change to default hyperparameters or public config keys; no baseline
  update was needed (`evaluate.py` passed against existing
  `eval/baseline.json`, 29/29 checks, 0 warn).

### Branch full regression (V4)

Executed at HEAD `619a9910ef99a99c17852a71e6d60c09d0357208` (code+docs before
this verification addendum):

| Command | Exit | Result |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests -q` | 0 | **382 passed in 36.29s** (0 failed, 0 skipped) |
| `python3 -m compileall -q rl_server tests scripts` | 0 | no output |
| `.venv-tools/bin/ruff check . --output-format=concise` | 0 | All checks passed |
| `.venv-tools/bin/mypy` | 0 | Success: no issues found in 31 source files |
| `CUDA_VISIBLE_DEVICES="" python3 scripts/run_checks.py unit lint typecheck e2e --envs DQNGymClassic --seconds 10 --run-dir .checks/v3_branch_run1` | 0 | all 4 suites passed; unit 382 passed; lint 0; typecheck 0; e2e 67 versions, 7.09 ver/s, exit 0 |
| `CUDA_VISIBLE_DEVICES="" python3 scripts/evaluate.py --run-dir .checks/v3_branch_run1 --judge off` | 0 | overall **pass**, 29/29 checks passed, 0 warn |

Evidence logs: `.state/evidence/v3/branch_run1/` (`pytest.log`,
`compileall.log`, `ruff.log`, `mypy.log`, `run_checks.log`, `evaluate.log`,
`rc.txt`).

## Gate table (executed status)

| Gate | Status | Evidence |
| --- | --- | --- |
| V0 Verification | PASS | `docs/engineering/RELEASE_VERIFICATION.md`, `.state/evidence/v3/pytest_phaseA.log` |
| V1 Toolchain | PASS | `.state/evidence/v3/toolchain_versions.txt`, `ruff_after_fix.log` |
| V2 Types | PASS | `.state/evidence/v3/mypy_baseline_full.log`, `mypy_after_fix.log` |
| V3 Optimization | PASS | `docs/engineering/OPTIMIZATION_LOG.md`, `.state/evidence/v3/bench_baseline.json`, `bench_final.json`, `e2e_after4/` |
| V4 Branch regression | PASS | `.state/evidence/v3/branch_run1/` |
| V5 Merge to main | PASS | merge commit `47c503d`, `.state/evidence/v3/main_run1/` |
| V6 Push + CI | PASS | CI run `53185299337` (success, 3m20s), `https://github.com/1998x-stack/rl_server/actions/runs/53185299337`, `.state/evidence/v3/gh_run_watch3.log` |


## Phase E — merge to `main` and post-merge verification (V5)

- Recorded merge intent in ledger; merged `recovery/r2-v2.1` into `main` with
  `git merge --no-ff recovery/r2-v2.1` -> merge commit
  `47c503dce40792b1a95b6a6dcd160132d4024673`, first parent
  `b444a7c19291bbe2bbe4fa5ab37a585b87f50860`, second parent
  `7b5c1e071fb1c4485273e3dd0337fcacf9321476`.
- Post-merge full suite on `main` (worktree `/workspace/data/xieming/codes/rl_server`):
  `pytest tests -q` -> **382 passed in 37.23s** (rc0); compileall rc0;
  ruff 0 (0.17.3); mypy 0 (2.4.1, 31 source files);
  `run_checks.py unit lint typecheck e2e --envs DQNGymClassic --seconds 10`
  -> all suites passed; `evaluate.py --judge off` -> overall **pass**,
  29/29 checks, 0 warn.
- Evidence: `.state/evidence/v3/main_run1/` (`pytest.log`, `compileall.log`,
  `ruff.log`, `mypy.log`, `run_checks.log`, `evaluate.log`, `rc.txt`,
  `summary.json`, `report.md`).



## Phase E — push and GitHub Actions (V6)

- Pushed `main` to `origin https://github.com/1998x-stack/rl_server` without
  force: `3bbb4d3..a1bff0d` then `a1bff0d..54e8a00` (fast-forward only).
- First CI run `53184003678` (`https://github.com/1998x-stack/rl_server/actions/runs/53184003678`)
  failed in `Independent evaluation` with 12 typecheck errors that were only
  visible when runtime dependencies were installed (`redis`/`torch`/`gymnasium`/
  `numpy` stubs; isolated `.venv-tools` had `ignore_missing_imports` hiding
  them). Added real annotations/casts at boundaries in `a1bff0d`:
  `safe_loads` accepts `str|bytes|bytearray`, `execute_command` for byte Redis
  list commands, heartbeat claim stored as string, dynamic `update_state`/
  `train_optim` access via `getattr`/`setattr`, `Box` action bounds and typed
  local arrays in `mujoco_validation.py`.
- Second CI run `53184853624`
  (`https://github.com/1998x-stack/rl_server/actions/runs/53184853624`) failed
  with 2 `redundant-cast` errors in `redis_cache.py`; fixed in `54e8a00`
  (cast `Any` at the sync redis boundary, keeping both isolated and
  dependency-installed mypy at 0 errors).
- Third CI run **53185299337** on `54e8a007031394b28c6550fea9134f04ec612b33`
  completed **success** in 3m20s (`{run_url}`): all steps passed including
  `pytest tests -q --maxfail=1`, pinned ruff/mypy isolated checks and
  `evaluate.py`. Evidence: `.state/evidence/v3/gh_run_list3.json`,
  `.state/evidence/v3/gh_run_watch3.log`, `.state/evidence/v3/push_main_run3.log`.
- Local post-fix full regression on main (`a1bff0d`): pytest 382 passed in
  36.47s; compileall/ruff/mypy(deps-aware) rc0; run_checks all pass;
  evaluate 29/29 pass 0 warn (`.state/evidence/v3/main_fix/`).
- Gate V6: **PASS**.
