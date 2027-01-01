# Recovery Matrix (R2 + V3.0 Release)

Derived from authoritative ledger `.state/recovery.sqlite3` at 2027-01-01T18:50:51Z.

## Provenance note

The R2 evidence archive (`docs/RL_Server_R2_Evidence.zip`, git blob SHA
`9121a070f74d1d1d92860d091a06d5c0c9fd420d`) contains 19 confirmed probe findings but
no enumerated R2-001..R2-049 issue file. The matrix below reconciles all 19
archive findings against current code and adds 30 independently discovered source-audit
defects plus 1 validation-discovered defect (R2-050). V3-* rows are the V3.0 release
verification/toolchain/performance/release phase entries; every row carries provenance
in `description` or `evidence`; archive-derived IDs are not silently mixed with new findings.

Current status counts: `{'CLOSED': 61, 'TERMINAL': 1, 'DISCOVERED': 3}`

Open P0: `['V3-006', 'V3-007', 'V3-008']`

## Issues (all ledger rows, R2 + V3)

| ID | Sev | Pri | Area | Status | Title | Files | Commit | Provenance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R2-001 | P0 | 1 | mathematics | CLOSED | DQN Dueling advantage centering is batch-global | rl_server/algorithms/dqn/network.py | a8a9d99ad8e4621f5fe8ea70376093ca138fdb1d | provenance=archive:probes:DQN_BATCH_INVARIANCE |
| R2-002 | P0 | 1 | mathematics | CLOSED | SAC soft Bellman target omits entropy bonus | rl_server/algorithms/sac/mujoco_normal.py | d6405884fa5357d9e2b92c39f07bc7ae223cf584 | provenance=archive:probes:SAC_SOFT_TARGET,torch-math:sac_actual |
| R2-003 | P0 | 1 | atomic-updates | CLOSED | GradsAggregator publishes a new version after update_state fails | rl_server/workers/grads_aggregator.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=archive:probes:AGG_OPTIMIZER_FAILURE,torch-math:agg_actual |
| R2-004 | P0 | 1 | atomic-updates | CLOSED | Aggregated gradient overflow is not detected before update | rl_server/workers/grads_aggregator.py,rl_server/entrypoints/train.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=archive:probes:GRAD_OVERFLOW_AND_VERSION_TYPE |
| R2-005 | P1 | 2 | trajectories | CLOSED | Non-int checkpoint version reaches gradient contract and raises TypeError | rl_server/core/gradient_contract.py,rl_server/workers/grads_aggregator.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=archive:probes:GRAD_OVERFLOW_AND_VERSION_TYPE,torch-probes:checkpoint |
| R2-006 | P3 | 5 | trajectories | TERMINAL | V3 truncation GAE golden regression lock | rl_server/core/trajectory_v3.py | - | provenance=archive:probes:V3_GAE_TRUNCATION_GOLDEN |
| R2-007 | P0 | 1 | atomic-updates | CLOSED | VectorTransitionAssembler mutates state before batch validation completes | rl_server/core/vector_adapter_v3.py | 1908890825fd27320a6cb29cc3b22b9ab8950bc4 | provenance=archive:probes:V3_PARTIAL_MUTATION |
| R2-008 | P1 | 2 | trajectories | CLOSED | RolloutBatch accepts NaN policy_version | rl_server/core/trajectory_v3.py | 1908890825fd27320a6cb29cc3b22b9ab8950bc4 | provenance=archive:probes:V3_NAN_VERSION |
| R2-009 | P1 | 2 | config | CLOSED | load_config silently ignores a missing explicit override file | rl_server/config/loader.py | 1908890825fd27320a6cb29cc3b22b9ab8950bc4 | provenance=archive:probes:CONFIG_MISSING_OVERRIDE |
| R2-010 | P0 | 1 | mathematics | CLOSED | PPO mixed ratio default is not the joint-action probability ratio | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py | de3fa265a408565a057603b7095b5d05c8821e31 | provenance=archive:probes:PPO_MIXED_RATIO |
| R2-011 | P0 | 1 | distributed | CLOSED | Redis push_grads swallows ConnectionError so retry decorator never retries | rl_server/transport/redis_cache.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=archive:more:REDIS_RETRY_SWALLOWED |
| R2-012 | P0 | 1 | distributed | CLOSED | Redis BRPOP is destructive; in-flight message is lost on consumer death | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=archive:more:REDIS_DESTRUCTIVE_POP |
| R2-013 | P0 | 1 | trajectories | CLOSED | Sampler relabels envelope sample_version with current TRAIN_VERSION | rl_server/workers/sampler.py | bb3ef420df88cabd770354bd3d82314f9acf8508 | provenance=archive:more:SAMPLER_VERSION_RELABELED |
| R2-014 | P1 | 2 | distributed | CLOSED | GradsAggregator shutdown ignores save_model/set_exit_flag failures | rl_server/workers/grads_aggregator.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=archive:more:SHUTDOWN_FALSE_SUCCESS |
| R2-015 | P1 | 2 | gpu | CLOSED | assign_gradients casts all gradients to float32 regardless of parameter dtype | rl_server/core/optim.py | d4378b747f816c31eec4eed0a3a0d50c98e4cc50 | provenance=archive:torch-probes:dtype |
| R2-016 | P0 | 1 | atomic-updates | CLOSED | load_model partially mutates live model when a checkpoint key has incompatible shape | rl_server/utils/checkpoint.py | d4378b747f816c31eec4eed0a3a0d50c98e4cc50 | provenance=archive:torch-probes:partial |
| R2-017 | P0 | 1 | mathematics | CLOSED | MaskedCategorical entropy disagrees with its distribution when all actions are masked | rl_server/algorithms/ppo/microrts.py | 3e1374b99706ac4501a282f0223f5bd629338ca8 | provenance=archive:torch-probes:mask |
| R2-018 | P0 | 1 | gpu | CLOSED | set_device mutates unused MODEL_CONFIG_DEVICE while algorithms read MODEL_CONFIG['DEVICE'] | rl_server/algorithms/__init__.py,rl_server/algorithms/*/*.py | f828ecdb0910cc3b013fc4213bee64a5b491cc25 | provenance=archive:torch-probes:device |
| R2-019 | P0 | 1 | mathematics | CLOSED | TD3 implementation lacks twin critics, target networks, delayed actor updates and Polyak smoothing | rl_server/algorithms/td3/mujoco_normal.py | 4babdbce38d5dff2cd46f1c08f14d48825a5edeb | provenance=archive:torch-probes:td3_actual |
| R2-020 | P0 | 1 | mathematics | CLOSED | PPO Normal/Beta GAE ignores the final transition and its reward | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py | de3fa265a408565a057603b7095b5d05c8821e31 | provenance=archive:torch-math:ppo_actual |
| R2-021 | P0 | 1 | trajectories | CLOSED | Continuous-control agents reset only on terminated, not truncated, and drop truncation identity | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | bb3ef420df88cabd770354bd3d82314f9acf8508 | provenance=independent-audit |
| R2-022 | P0 | 1 | trajectories | CLOSED | DQN conflates truncation with termination in stored transitions | rl_server/algorithms/dqn/agent.py,rl_server/algorithms/dqn/calculator.py | bb3ef420df88cabd770354bd3d82314f9acf8508 | provenance=independent-audit |
| R2-023 | P1 | 2 | mathematics | CLOSED | DQN target-network sync is tied to a local trainer batch counter | rl_server/algorithms/dqn/calculator.py | 292420a32ff3b6de392b779fa3f40239f48c0d37 | provenance=independent-audit |
| R2-024 | P1 | 2 | mathematics | CLOSED | DQN epsilon-greedy exploration uses one coin flip for the whole env batch | rl_server/algorithms/dqn/agent.py | 292420a32ff3b6de392b779fa3f40239f48c0d37 | provenance=independent-audit |
| R2-025 | P0 | 1 | trajectories | CLOSED | DQN calculator synthesizes next_state from consecutive sample rows instead of explicit next observation | rl_server/algorithms/dqn/calculator.py | bb3ef420df88cabd770354bd3d82314f9acf8508 | provenance=independent-audit |
| R2-026 | P1 | 2 | mathematics | CLOSED | MicroRTS GAE drops the final transition and exposes no trainer metrics | rl_server/algorithms/ppo/microrts.py | 7df9e83b969c7e7de881693d970216a5b077f8f7 | provenance=independent-audit |
| R2-027 | P1 | 2 | mathematics | CLOSED | MicroRTSAgent skips base init and argmax multiplies probabilities by masks | rl_server/algorithms/ppo/microrts.py | 3e1374b99706ac4501a282f0223f5bd629338ca8 | provenance=independent-audit |
| R2-028 | P1 | 2 | mathematics | CLOSED | SAC get_calculate_data applies raw unbounded log_prob to tanh-squashed actions | rl_server/algorithms/sac/mujoco_normal.py | d6405884fa5357d9e2b92c39f07bc7ae223cf584 | provenance=independent-audit |
| R2-029 | P0 | 1 | atomic-updates | CLOSED | train.py increments version before update_state and retries failed update without rollback | rl_server/entrypoints/train.py | 9d1639830fcbfae4923d7e5b7cfae4e2741ea585 | provenance=independent-audit |
| R2-030 | P2 | 3 | code-quality | CLOSED | train.py defines _suggested_lag twice with incompatible signatures | rl_server/entrypoints/train.py | 9d1639830fcbfae4923d7e5b7cfae4e2741ea585 | provenance=independent-audit |
| R2-031 | P1 | 2 | observability | CLOSED | TrainerWorker exit log is unreachable after continue | rl_server/workers/trainer.py | 9d1639830fcbfae4923d7e5b7cfae4e2741ea585 | provenance=independent-audit |
| R2-032 | P1 | 2 | distributed | CLOSED | Redis _reconnect drops connection pool and socket timeout configuration | rl_server/transport/redis_cache.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-033 | P0 | 1 | distributed | CLOSED | Redis experience/gradient envelopes use arbitrary pickle deserialization | rl_server/transport/redis_cache.py,rl_server/transport/serialization.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-034 | P1 | 2 | distributed | CLOSED | Redis gradient queue has no bounded capacity/backpressure | rl_server/transport/redis_cache.py,rl_server/workers/trainer.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-035 | P0 | 1 | distributed | CLOSED | Redis messages lack stable message/run IDs and deduplication | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-036 | P0 | 1 | distributed | CLOSED | GradsAggregator has no publisher lease/fencing token | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | ef4d80ec6854d62709dd1ec07937b2bcc5321646 | provenance=independent-audit |
| R2-037 | P0 | 1 | distributed | CLOSED | Checkpoint does not persist full resume state | rl_server/utils/checkpoint.py,rl_server/entrypoints/train.py | 073b2bb528a3e7bcd491cfa454a8b4472c977f34 | provenance=independent-audit |
| R2-038 | P2 | 3 | distributed | CLOSED | Checkpoint save version token not normalized and timestamp has second granularity | rl_server/utils/checkpoint.py | 073b2bb528a3e7bcd491cfa454a8b4472c977f34 | provenance=independent-audit |
| R2-039 | P1 | 2 | mathematics | CLOSED | Calculators do not validate finite outputs/extreme ratios before emitting gradients | rl_server/algorithms/ppo/*.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | e718a9ddb01c3421e41704a4bf3db3f2f5c10b24 | provenance=independent-audit |
| R2-040 | P0 | 1 | trajectories | CLOSED | Agent check_single_env loops only on terminated and can hang forever on time-limit truncation | rl_server/algorithms/dqn/agent.py,rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | bb3ef420df88cabd770354bd3d82314f9acf8508 | provenance=independent-audit |
| R2-041 | P2 | 3 | code-quality | CLOSED | PPO Normal gradient list/metrics use all parameters instead of trainable_parameters | rl_server/algorithms/ppo/mujoco_normal.py | 292420a32ff3b6de392b779fa3f40239f48c0d37 | provenance=independent-audit |
| R2-042 | P1 | 2 | atomic-updates | CLOSED | GradsAggregator shutdown saves pending unpublished version as if committed | rl_server/workers/grads_aggregator.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=independent-audit |
| R2-043 | P1 | 2 | config | CLOSED | Config schema validation is not wired into entrypoints | rl_server/config/schema.py,rl_server/entrypoints/*.py | 870bf4dc6f422b76d5575e0a86ec8bd9bc2b719b | provenance=independent-audit |
| R2-044 | P1 | 2 | distributed | CLOSED | Redis push_exps WATCH loop can spin forever under contention | rl_server/transport/redis_cache.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-045 | P1 | 2 | distributed | CLOSED | Redis pop errors are indistinguishable from empty queue | rl_server/transport/redis_cache.py | 97605a468f56454152e2f67958fd8d2434bbc86f | provenance=independent-audit |
| R2-046 | P1 | 2 | gpu | CLOSED | Device/dtype propagation is inconsistent between shared model, calculators and workers | rl_server/algorithms/__init__.py,rl_server/entrypoints/train.py,rl_server/core/optim.py | 28a7707e1ddd2c733ada4e86d31b4602a72f9ebf | provenance=independent-audit |
| R2-047 | P1 | 2 | trajectories | CLOSED | All spawned samplers/trainers receive identical fixed RNG seed | rl_server/workers/sampler.py,rl_server/workers/trainer.py,rl_server/workers/checker.py,rl_server/utils/process.py | e1537d3781bf868764366c0a5a9386c166706bf5 | provenance=independent-audit |
| R2-048 | P1 | 2 | distributed | CLOSED | GradsAggregator broad except loop hides repeated failures with no escalation/watchdog | rl_server/workers/grads_aggregator.py | c5db038a38a553d9b1ced5d7ad38f15c62907a8a | provenance=independent-audit |
| R2-049 | P1 | 2 | distributed | CLOSED | GradsAggregator has no committed-progress watchdog/heartbeat | rl_server/workers/grads_aggregator.py | 4b8144fe1d346ec5d647cc4a38bb713fd57f4178 | provenance=independent-audit |
| R2-050 | P1 | 6 | scientific-validation | CLOSED | MuJoCo environment selection hard-coded; InvertedPendulum unsupported | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/sac/mujoco_normal.py,rl_server/algorithms/td3/mujoco_normal.py | fecd098325ec9fa0d1ca9ee6c629c9dd8d87f123 | runs/mujoco_e0_probe.json |
| R2-051 | P1 | 4 | distributed | CLOSED | RedisTrainer nacks/recovers experiences and bounds grads queue | rl_server/entrypoints/trainer.py,rl_server/workers/grads_aggregator.py | fb0324d8898a0cbb66b769e5ce6b0d21d2be93b5 | tests/unit/test_golden_review_fixes.py |
| R2-052 | P2 | 5 | mathematics | CLOSED | SAC/TD3 critic requires_grad leak and implicit algorithm revisions | rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py,rl_server/algorithms/__init__.py | fb0324d8898a0cbb66b769e5ce6b0d21d2be93b5 | tests/unit/test_golden_review_fixes.py |
| R2-053 | P2 | 6 | distributed | CLOSED | Redis retry logging loses exception and optional transport knobs are not plumbed | rl_server/transport/redis_cache.py,rl_server/entrypoints/trainer.py,rl_server/entrypoints/grads.py,rl_server/entrypoints/sample.py | fb0324d8898a0cbb66b769e5ce6b0d21d2be93b5 | tests/unit/test_golden_review_fixes.py |
| V3-001 | P0 | 1 | verification | CLOSED | Independent release verification and RELEASE_VERIFICATION.md | docs/engineering/PROMPT_V3.0.md | 99afb92d81bbe81b38d2e954b9ade6266263c441 |  |
| V3-002 | P1 | 1 | toolchain | CLOSED | Pinned toolchain ruff 0.17.3/mypy 2.4.1 and zero ruff findings | ruff.toml,run_ppo_swimmer.py,scripts/mujoco_validation.py | 9ec53f6c69ab02827d639138486a65c095c3b2da |  |
| V3-003 | P1 | 1 | toolchain | CLOSED | Record mypy baseline and reduce real type errors without ignores | mypy.ini,rl_server,scripts | c8f676ccc9b11eb0228e3e41f94330f6830d0ec0 |  |
| V3-004 | P1 | 1 | performance | CLOSED | Core microbenchmark harness and before/after baseline | scripts/bench_core.py,docs/engineering/OPTIMIZATION_LOG.md | bfa0aa914ddcf0d45f15eaba31a2540ce8bdbc4c |  |
| V3-005 | P1 | 1 | performance | CLOSED | Systematic measured optimizations without quality regression | rl_server,docs/engineering/OPTIMIZATION_LOG.md | 619a9910ef99a99c17852a71e6d60c09d0357208 |  |
| V3-006 | P0 | 1 | release | DISCOVERED | Full branch regression before release | docs/engineering/RELEASE_VERIFICATION.md | - |  |
| V3-007 | P0 | 1 | release | DISCOVERED | Merge recovery/r2-v2.1 into main --no-ff and re-run full suite on main | main | - |  |
| V3-008 | P0 | 1 | release | DISCOVERED | Push main to origin and watch GitHub Actions python-regression to completion | .github/workflows/python-regression.yml | - |  |
| V3-009 | P2 | 2 | performance | CLOSED | Optimize trajectory_v3.compute_gae loop (3.06x) | rl_server/core/trajectory_v3.py,tests/v3/test_v3b_trajectory.py | bfa0aa914ddcf0d45f15eaba31a2540ce8bdbc4c | .state/evidence/v3/bench_opt1_gae_v3.json |
| V3-010 | P2 | 2 | performance | CLOSED | Optimize ppo_utils.compute_gae_tensors loop (2.70x) | rl_server/core/ppo_utils.py,tests/unit/test_golden_ppo.py | 8254b8eebf0e2b5c1a8aee215fca4280b81e87bd | .state/evidence/v3/bench_opt2_ppo_gae.json |
| V3-011 | P2 | 2 | performance | CLOSED | Optimize atomic update optimizer snapshot (1.80x) | rl_server/core/optim.py,tests/unit/test_golden_checkpoint_optim.py | ab35972a9cf0317367b07b1b4d138458e652c986 | .state/evidence/v3/bench_opt3_atomic_update.json |
| V3-012 | P2 | 2 | performance | CLOSED | Optimize ExperienceBuffer.sample_transitions (2.11x) | rl_server/core/buffers.py,tests/unit/test_exps.py | 985fb5bd950c80a18652cfa9a0f8dd0cfc2ee5bf | .state/evidence/v3/bench_opt4_replay.json |

## Gates

| Gate | Status | Evidence | Notes |
| --- | --- | --- | --- |
| A0 | PASS | .state/evidence/baseline/environment.json, .state/evidence/r2_archive/README.txt, .state/evidence/gpu/nvidia_smi_20270101.txt | archive blob SHA verified; fresh host baseline and GPU occupancy snapshot recorded |
| A1 | PASS | .state/evidence/a1_math_golden.log, .state/evidence/pytest_final.log | 147 golden/math tests passed; full suite 377 passed; all R2 math P0/P1 closed |
| A2 | PASS | .state/evidence/a2_reliability.log, .state/evidence/pytest_final.log | 82 reliability/fault tests passed; full suite 377 passed; atomic/Redis/checkpoint/fencing/watchdog/review fixes verified |
| A3 | PASS | .state/evidence/a3_e2e/manifest.json, .state/evidence/a3_e2e/train.out, .state/evidence/a3_e2e/check.out | local CPU DQNGymClassic 259 versions, clean shutdown exit 0, independent check version 259 episodes=2 rc0 |
| A4 | PASS | .state/evidence/mujoco/summary.json, .state/evidence/mujoco/mujoco_E0_*, .state/evidence/mujoco/mujoco_E4_* | preregistered CPU MuJoCo E0-E4 executed; E3b/E4 InvertedPendulum promotion criteria PASS; Swimmer E3 negative/INCONCLUSIVE; historical comparison NOT_RUN; E5 not run |
| A5 | BLOCKED | .state/evidence/gpu/nvidia_smi_20270101.txt, .state/evidence/pytest_final.log | device/dtype propagation fixed and validated on CPU/meta (R2-018/046); actual CUDA checks not admitted because all 8 shared GPUs occupied by other users, no owned/free device |
| A6 | BLOCKED | .state/evidence/gpu/nvidia_smi_20270101.txt | multi-GPU scale/endurance cannot be admitted on shared host without owned GPU capacity; CPU E4 throughput 7755 steps/s aggregate reported only |
| V0 | PASS | docs/engineering/RELEASE_VERIFICATION.md,.state/evidence/v3/pytest_phaseA.log,.state/evidence/v3/compileall_phaseA.log | Independently re-executed: pytest 377 passed/0 failed/0 skipped, compileall rc0, ledger 52 CLOSED+1 TERMINAL (R2-006 archive-only no SHA) with valid ancestor SHAs, 35 intents ACKNOWLEDGED, A3 re-derived 259 versions/exit 0/checker v259 episodes=2, five spot-checks file:line |
| V1 | PASS | .state/evidence/v3/toolchain_versions.txt,.state/evidence/v3/ruff_after_fix.log | ruff==0.17.3 and mypy==2.4.1 installed in .venv-tools; ruff check . => All checks passed! (0 findings); two pre-existing F841 fixed without noqa |
| V2 | PASS | .state/evidence/v3/mypy_baseline_raw.log,.state/evidence/v3/mypy_baseline_full.log,.state/evidence/v3/mypy_after_fix.log | mypy==2.4.1 baseline recorded (raw config 1 blocking duplicate-module error; with explicit_package_bases 15 real errors in 6 files); all 15 fixed with real annotations, zero type: ignore; final mypy Success: no issues found in 30 source files |
| V3 | PASS | docs/engineering/OPTIMIZATION_LOG.md,.state/evidence/v3/bench_baseline.json,.state/evidence/v3/bench_final.json,.state/evidence/v3/e2e_after4/summary.json | Bench harness scripts/bench_core.py (9 hot paths, CPU/1 thread, 5 repeats): kept 4 measured wins (trajectory GAE 3.08x, PPO GAE 2.66x, replay sampling 2.14x, atomic update 1.81x); e2e DQNGymClassic 54->64 versions, 5.78->6.75 ver/s (+16.8%), no quality regression vs eval/baseline.json; every change logged |
| V4 | PASS | .state/evidence/v3/branch_run1/pytest.log,.state/evidence/v3/branch_run1/ruff.log,.state/evidence/v3/branch_run1/mypy.log,.state/evidence/v3/branch_run1/rc.txt | Full branch regression: pytest 382 passed/0 failed/0 skipped, compileall rc0, ruff 0 findings, mypy 0 errors, run_checks unit/lint/typecheck/e2e all pass, evaluate.py overall pass 29/29 checks 0 warn (e2e DQNGymClassic 67 versions, 7.09 ver/s) |
| V5 | NOT_RUN | - | V3.0 release gate; not yet executed |
| V6 | NOT_RUN | - | V3.0 release gate; not yet executed |
