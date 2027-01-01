# V3.0 Optimization Log

All measurements are CPU-only (`CUDA_VISIBLE_DEVICES=""`), single-threaded
(`torch.set_num_threads(1)`), >=3 repeats, on the same host/worktree. Every
optimization follows hypothesis -> patch -> targeted test -> microbenchmark ->
regression subset -> keep/revert. Unmeasured changes are reverted.

## Baseline environment

- Python 3.10.12, torch 2.10.0+cu128 (CPU), numpy 2.2.6, CPU count 144.
- Microbenchmark command:
  `CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --json-out .state/evidence/v3/bench_baseline.json`
- Baseline JSON/log: `.state/evidence/v3/bench_baseline.json`, `.state/evidence/v3/bench_baseline.log`.
- Repeats: 5; device: cpu; torch threads: 1.

| Benchmark (ms/call) | mean | median | min | max | stdev | spread |
| --- | --- | --- | --- | --- | --- | --- |
| `trajectory_v3_gae` | 1.9089 | 1.9091 | 1.9038 | 1.9121 | 0.0032 | 0.2% |
| `ppo_gae_tensors` | 5.8617 | 5.8596 | 5.8502 | 5.8762 | 0.0117 | 0.2% |
| `replay_sample_transitions` | 0.6381 | 0.6380 | 0.6222 | 0.6494 | 0.0106 | 1.7% |
| `redis_safe_dumps` | 0.5723 | 0.5720 | 0.5676 | 0.5760 | 0.0034 | 0.6% |
| `redis_safe_loads` | 0.2403 | 0.2404 | 0.2391 | 0.2413 | 0.0009 | 0.4% |
| `vector_transition_step` | 0.0637 | 0.0637 | 0.0635 | 0.0640 | 0.0002 | 0.3% |
| `dqn_policy_forward` | 0.0658 | 0.0657 | 0.0652 | 0.0663 | 0.0004 | 0.6% |
| `gradient_batch_validation` | 0.0281 | 0.0281 | 0.0278 | 0.0286 | 0.0003 | 1.0% |
| `optimizer_atomic_update` | 1.2760 | 1.2737 | 1.2696 | 1.2884 | 0.0061 | 0.5% |

## End-to-end baseline (`scripts/run_checks.py e2e`)

Command:
`CUDA_VISIBLE_DEVICES="" python3 scripts/run_checks.py e2e --envs DQNGymClassic --seconds 10 --run-dir .checks/v3_e2e_baseline`

- Result: `status=passed`, exit 0, 54 versions, accepted=54, rejected=0,
  reject_pct=0.0, queue_grads=0, sample_lag=50 (last progress line),
  arrival_lag_p95=9, q_loss=0.015, grad_norm=2.866, versions/sec=5.78
  (shutdown summary; last progress line 7.30 ver/s), shutdown_s=2.52,
  graceful exit code 0, 0 errors/warnings/worker deaths/semaphore leaks.
- Evidence: `.state/evidence/v3/e2e_baseline/` (`summary.json`,
  `train_main_local.log`), `.state/evidence/v3/e2e_baseline_run.log`.

### `eval/baseline.json` quality metrics that must not regress

| Env | versions/sec | reject_pct | sample_lag (first->last) | arrival_lag_p95 (first->last) | grad_norm (first->last) | q_loss (first->last) |
| --- | --- | --- | --- | --- | --- | --- |
| DQNGymClassic | 7.81 | 0.9 | 1->109 | 0->12 | 2.962->3.423 | 0.0157->0.01536 |
| MujocoNormal | 7.38 | 2.6 | 1->18 | 0->20 | 893->1385 | n/a (policy/value_loss) |
| MujocoBeta | 6.95 | 9.8 | 1->58 | 0->24 | 6.621->6.608 | n/a |
| SACMujocoNormal | 5.64 | 28.2 | 1->48 | 0->30 | 3.9->3.806 | 0.5323->0.5041 |
| TD3MujocoNormal | 7.58 | 0.0 | 1->41 | 0->15 | 3.653->0.8368 | 0.2194->0.08271 |
| MicroRTS | 3.34 | 0.0 | 1->8 | 0->1 | 1.642->4.449 | n/a |
| DQNAtari | 2.28 | 0.0 | 1->30 | 0->2 | 10.0->10.0 (preclip 3025->9364) | 10.35->26.86 |

Baseline host in `eval/baseline.json` is cpu_count=12; current host is
cpu_count=144, so `evaluate.py` conditionally skips absolute throughput
comparison (documented in `_hosts_comparable`) while still checking quality
metrics/trends and unit/lint/typecheck floors. No baseline update is performed
unless an explicit justified decision is recorded below.

## Optimization 1 — Vectorize `trajectory_v3.compute_gae` loop (V3-009)

- Hypothesis: `compute_gae` recomputes per-step `delta`, masks and `np.where`
  allocations inside the Python loop; precomputing deltas/decay and updating a
  preallocated advantages array removes redundant O(T*N) work while preserving
  exact arithmetic order.
- Patch: `rl_server/core/trajectory_v3.py` — precompute `deltas` and `decay`,
  use `np.empty_like` + in-place invalid-row zeroing, identical recurrence.
- Golden/regression test: added
  `tests/v3/test_v3b_trajectory.py::test_compute_gae_matches_explicit_reference_loop`;
  all 8 trajectory tests pass. Also verified bitwise equality against the old
  formula on 50 randomized rollouts.
- Benchmark command:
  `CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --cases trajectory_v3_gae --json-out .state/evidence/v3/bench_opt1_gae_v3.json`
- Before: 1.9089 +/- 0.0032 ms/call (spread 0.2%)
- After: 0.6239 +/- 0.0052 ms/call (spread 0.8%)
- Result: **KEEP** — 3.06x faster (67.3% latency reduction), numerics bitwise equal.

## Optimization 2 — Precompute decay/deltas in `ppo_utils.compute_gae_tensors` (V3-010)

- Hypothesis: the torch GAE loop recomputes boolean masks and dtype casts for
  every time step; hoisting `not_term`, `deltas` and `decay` out of the loop
  removes per-step tensor overhead while keeping the exact same arithmetic
  order.
- Patch: `rl_server/core/ppo_utils.py` — precompute `not_term_mask`, `deltas`,
  `decay`; use `torch.empty_like` for advantages; loop does one multiply+add.
- Golden/regression test: added
  `tests/unit/test_golden_ppo.py::test_compute_gae_tensors_matches_explicit_reference_loop`;
  existing PPO Normal/Beta/MicroRTS GAE goldens pass; bitwise equality verified
  on 30 randomized tensor trials.
- Benchmark command:
  `CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --cases ppo_gae_tensors --json-out .state/evidence/v3/bench_opt2_ppo_gae.json`
- Before: 5.8617 +/- 0.0117 ms/call (spread 0.2%)
- After: 2.1684 +/- 0.0070 ms/call (spread 0.3%)
- Result: **KEEP** — 2.70x faster (63.0% latency reduction), numerics bitwise equal.

## Optimization 3 — Fast isolated optimizer-state snapshot in `core/optim.py` (V3-011)

- Hypothesis: `snapshot_training_state` spends most of `apply_update_atomic` in
  `copy.deepcopy(optimizer.state_dict())`; recursive cloning of tensors and
  plain containers produces an identical isolated snapshot much faster.
- Patch: `rl_server/core/optim.py` — added `_clone_state_value` (tensors
  detach+clone, dict/list/tuple recurse, immutable scalars pass through,
  fallback keeps `copy.deepcopy`) and use it in `snapshot_training_state`.
- Regression test: added
  `tests/unit/test_golden_checkpoint_optim.py::test_snapshot_training_state_fast_clone_is_isolated_and_restorable`;
  checkpoint/optimizer/train-atomicity/aggregator subset 25 -> 26 passed.
- Benchmark command:
  `CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --cases optimizer_atomic_update --json-out .state/evidence/v3/bench_opt3_atomic_update.json`
- Before: 1.2760 +/- 0.0061 ms/call (spread 0.5%)
- After: 0.7073 +/- 0.0087 ms/call (spread 1.2%)
- Result: **KEEP** — 1.80x faster (44.6% latency reduction), rollback
  isolation/restore semantics preserved.

## Optimization 4 — Faster uniform replay sampling in `ExperienceBuffer.sample_transitions` (V3-012)

- Hypothesis: `sample_transitions` is called 64x per DQN gradient batch and
  spends ~45% of its time in legacy `np.random.choice(..., replace=False)`
  (permutation) plus per-field list comprehensions. Uniform sampling without
  replacement via first-occurrence rejection sampling (`randint` + order-
  preserving dedup) has the same distribution and avoids the permutation cost;
  `zip(*rows)` builds field tuples once.
- Patch: `rl_server/core/buffers.py` — rejection sampling (uniform without
  replacement; retains insufficient-data `ValueError`), `zip(*rows)` field
  extraction, preserves legacy `terminated is None -> done` fallback.
- Note: RNG consumption differs from legacy permutation while the sampling
  distribution (uniform without replacement) is unchanged.
- Regression tests: added
  `tests/unit/test_exps.py::test_sample_transitions_unique_and_respects_boundary_flags`
  and `test_sample_transitions_legacy_none_terminated_falls_back_to_done`;
  replay/buffers/DQN/SAC/TD3/trajectory subset 37 -> 39 passed.
- Benchmark command:
  `CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --cases replay_sample_transitions --json-out .state/evidence/v3/bench_opt4_replay.json`
- Before: 0.6381 +/- 0.0106 ms/call (spread 1.7%)
- After: 0.3018 +/- 0.0062 ms/call (spread 2.0%)
- Result: **KEEP** — 2.11x faster (52.7% latency reduction).

## End-to-end result after optimizations 1–4

Command:
`CUDA_VISIBLE_DEVICES="" python3 scripts/run_checks.py e2e --envs DQNGymClassic --seconds 10 --run-dir .checks/v3_e2e_after4`

- Result: `status=passed`, exit 0, **64 versions** (baseline 54), accepted=65
  (one accepted batch pending at signal), rejected=0, reject_pct=0.0,
  queue_grads=0, sample_lag=60, arrival_lag_p95=11, q_loss=0.01481,
  grad_norm=2.966, **versions_per_sec=6.75** (baseline 5.78; **+16.8%**),
  shutdown_s=2.67, graceful exit 0, 0 errors/warnings/worker deaths/semaphore
  leaks.
- Quality metrics vs `eval/baseline.json`: reject_pct 0.0 <= 0.9, sample_lag 60
  (limit 200), arrival_lag_p95 11 (limit 100), grad_norm 2.966 (limit 29.62),
  q_loss 0.01481 (healthy, baseline trend 0.0157->0.01536). No regression.
- Evidence: `.state/evidence/v3/e2e_after4_run.log`,
  `.checks/v3_e2e_after4/` (local run artifact; summary/log copied below).

## Final microbenchmark summary (5 repeats, CPU, 1 thread)

Command:
`CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 --json-out .state/evidence/v3/bench_final.json`

Evidence: `.state/evidence/v3/bench_final.json`, `.state/evidence/v3/bench_final.log`.

| Benchmark | Baseline mean ms | Final mean ms | Speedup | Spread (final) |
| --- | --- | --- | --- | --- |
| `trajectory_v3_gae` | 1.9089 | 0.6197 | 3.08x | 0.7% |
| `ppo_gae_tensors` | 5.8617 | 2.2016 | 2.66x | 1.7% |
| `replay_sample_transitions` | 0.6381 | 0.2977 | 2.14x | 3.6% |
| `optimizer_atomic_update` | 1.2760 | 0.7037 | 1.81x | 0.9% |
| `redis_safe_dumps` (unchanged) | 0.5723 | 0.5683 | 1.00x | 0.7% |
| `redis_safe_loads` (unchanged) | 0.2403 | 0.2406 | 1.00x | 0.5% |
| `vector_transition_step` (unchanged) | 0.0637 | 0.0632 | 1.01x | 0.6% |
| `dqn_policy_forward` (unchanged) | 0.0658 | 0.0668 | 0.99x | 0.8% |
| `gradient_batch_validation` (unchanged) | 0.0281 | 0.0266 | 1.06x | 1.2% |

`redis_safe_dumps` is dominated by zlib compression (~0.46 ms of 0.57 ms);
changing compression level/format would alter wire size/compatibility and was
not accepted. `vector_transition_step` is mostly uuid4/copy overhead (~0.06 ms)
and `dqn_policy_forward` is already tiny; no change attempted there.
