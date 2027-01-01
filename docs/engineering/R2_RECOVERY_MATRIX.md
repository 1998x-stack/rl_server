# R2 Recovery Matrix

Derived from authoritative ledger `.state/recovery.sqlite3` at 2027-01-01T15:20:39Z.

## Provenance note

The R2 evidence archive (`docs/RL_Server_R2_Evidence.zip`, git blob SHA
`9121a070f74d1d1d92860d091a06d5c0c9fd420d`) contains 19 confirmed probe findings but
no enumerated R2-001..R2-049 issue file. The 49-item matrix below reconciles all 19
archive findings against current code and adds 30 independently discovered defects from
source audit in this worktree. Every row carries its provenance in `description`;
archive-derived IDs are not silently mixed with new findings.

Current status counts: `{'REPRODUCED': 21, 'TERMINAL': 1, 'DISCOVERED': 27}`

Open P0: `['R2-001', 'R2-002', 'R2-003', 'R2-004', 'R2-007', 'R2-010', 'R2-011', 'R2-012', 'R2-013', 'R2-016', 'R2-017', 'R2-018', 'R2-019', 'R2-020', 'R2-021', 'R2-022', 'R2-025', 'R2-029', 'R2-033', 'R2-035', 'R2-036', 'R2-037', 'R2-040']`

## Issues (R2-001 .. R2-049)

| ID | Sev | Pri | Area | Status | Title | Files | Commit | Provenance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R2-001 | P0 | 1 | mathematics | REPRODUCED | DQN Dueling advantage centering is batch-global | rl_server/algorithms/dqn/network.py | - | provenance=archive:probes:DQN_BATCH_INVARIANCE |
| R2-002 | P0 | 1 | mathematics | REPRODUCED | SAC soft Bellman target omits entropy bonus | rl_server/algorithms/sac/mujoco_normal.py | - | provenance=archive:probes:SAC_SOFT_TARGET,torch-math:sac_actual |
| R2-003 | P0 | 1 | atomic-updates | REPRODUCED | GradsAggregator publishes a new version after update_state fails | rl_server/workers/grads_aggregator.py | - | provenance=archive:probes:AGG_OPTIMIZER_FAILURE,torch-math:agg_actual |
| R2-004 | P0 | 1 | atomic-updates | REPRODUCED | Aggregated gradient overflow is not detected before update | rl_server/workers/grads_aggregator.py,rl_server/entrypoints/train.py | - | provenance=archive:probes:GRAD_OVERFLOW_AND_VERSION_TYPE |
| R2-005 | P1 | 2 | trajectories | REPRODUCED | Non-int checkpoint version reaches gradient contract and raises TypeError | rl_server/core/gradient_contract.py,rl_server/workers/grads_aggregator.py | - | provenance=archive:probes:GRAD_OVERFLOW_AND_VERSION_TYPE,torch-probes:checkpoint |
| R2-006 | P3 | 5 | trajectories | TERMINAL | V3 truncation GAE golden regression lock | rl_server/core/trajectory_v3.py | - | provenance=archive:probes:V3_GAE_TRUNCATION_GOLDEN |
| R2-007 | P0 | 1 | atomic-updates | REPRODUCED | VectorTransitionAssembler mutates state before batch validation completes | rl_server/core/vector_adapter_v3.py | - | provenance=archive:probes:V3_PARTIAL_MUTATION |
| R2-008 | P1 | 2 | trajectories | REPRODUCED | RolloutBatch accepts NaN policy_version | rl_server/core/trajectory_v3.py | - | provenance=archive:probes:V3_NAN_VERSION |
| R2-009 | P1 | 2 | config | REPRODUCED | load_config silently ignores a missing explicit override file | rl_server/config/loader.py | - | provenance=archive:probes:CONFIG_MISSING_OVERRIDE |
| R2-010 | P0 | 1 | mathematics | REPRODUCED | PPO mixed ratio default is not the joint-action probability ratio | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py | - | provenance=archive:probes:PPO_MIXED_RATIO |
| R2-011 | P0 | 1 | distributed | REPRODUCED | Redis push_grads swallows ConnectionError so retry decorator never retries | rl_server/transport/redis_cache.py | - | provenance=archive:more:REDIS_RETRY_SWALLOWED |
| R2-012 | P0 | 1 | distributed | REPRODUCED | Redis BRPOP is destructive; in-flight message is lost on consumer death | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | - | provenance=archive:more:REDIS_DESTRUCTIVE_POP |
| R2-013 | P0 | 1 | trajectories | REPRODUCED | Sampler relabels envelope sample_version with current TRAIN_VERSION | rl_server/workers/sampler.py | - | provenance=archive:more:SAMPLER_VERSION_RELABELED |
| R2-014 | P1 | 2 | distributed | REPRODUCED | GradsAggregator shutdown ignores save_model/set_exit_flag failures | rl_server/workers/grads_aggregator.py | - | provenance=archive:more:SHUTDOWN_FALSE_SUCCESS |
| R2-015 | P1 | 2 | gpu | REPRODUCED | assign_gradients casts all gradients to float32 regardless of parameter dtype | rl_server/core/optim.py | - | provenance=archive:torch-probes:dtype |
| R2-016 | P0 | 1 | atomic-updates | REPRODUCED | load_model partially mutates live model when a checkpoint key has incompatible shape | rl_server/utils/checkpoint.py | - | provenance=archive:torch-probes:partial |
| R2-017 | P0 | 1 | mathematics | REPRODUCED | MaskedCategorical entropy disagrees with its distribution when all actions are masked | rl_server/algorithms/ppo/microrts.py | - | provenance=archive:torch-probes:mask |
| R2-018 | P0 | 1 | gpu | REPRODUCED | set_device mutates unused MODEL_CONFIG_DEVICE while algorithms read MODEL_CONFIG['DEVICE'] | rl_server/algorithms/__init__.py,rl_server/algorithms/*/*.py | - | provenance=archive:torch-probes:device |
| R2-019 | P0 | 1 | mathematics | REPRODUCED | TD3 implementation lacks twin critics, target networks, delayed actor updates and Polyak smoothing | rl_server/algorithms/td3/mujoco_normal.py | - | provenance=archive:torch-probes:td3_actual |
| R2-020 | P0 | 1 | mathematics | REPRODUCED | PPO Normal/Beta GAE ignores the final transition and its reward | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py | - | provenance=archive:torch-math:ppo_actual |
| R2-021 | P0 | 1 | trajectories | DISCOVERED | Continuous-control agents reset only on terminated, not truncated, and drop truncation identity | rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | - | provenance=independent-audit |
| R2-022 | P0 | 1 | trajectories | REPRODUCED | DQN conflates truncation with termination in stored transitions | rl_server/algorithms/dqn/agent.py,rl_server/algorithms/dqn/calculator.py | - | provenance=independent-audit |
| R2-023 | P1 | 2 | mathematics | DISCOVERED | DQN target-network sync is tied to a local trainer batch counter | rl_server/algorithms/dqn/calculator.py | - | provenance=independent-audit |
| R2-024 | P1 | 2 | mathematics | DISCOVERED | DQN epsilon-greedy exploration uses one coin flip for the whole env batch | rl_server/algorithms/dqn/agent.py | - | provenance=independent-audit |
| R2-025 | P0 | 1 | trajectories | DISCOVERED | DQN calculator synthesizes next_state from consecutive sample rows instead of explicit next observation | rl_server/algorithms/dqn/calculator.py | - | provenance=independent-audit |
| R2-026 | P1 | 2 | mathematics | DISCOVERED | MicroRTS GAE drops the final transition and exposes no trainer metrics | rl_server/algorithms/ppo/microrts.py | - | provenance=independent-audit |
| R2-027 | P1 | 2 | mathematics | DISCOVERED | MicroRTSAgent skips base init and argmax multiplies probabilities by masks | rl_server/algorithms/ppo/microrts.py | - | provenance=independent-audit |
| R2-028 | P1 | 2 | mathematics | DISCOVERED | SAC get_calculate_data applies raw unbounded log_prob to tanh-squashed actions | rl_server/algorithms/sac/mujoco_normal.py | - | provenance=independent-audit |
| R2-029 | P0 | 1 | atomic-updates | DISCOVERED | train.py increments version before update_state and retries failed update without rollback | rl_server/entrypoints/train.py | - | provenance=independent-audit |
| R2-030 | P2 | 3 | code-quality | DISCOVERED | train.py defines _suggested_lag twice with incompatible signatures | rl_server/entrypoints/train.py | - | provenance=independent-audit |
| R2-031 | P1 | 2 | observability | DISCOVERED | TrainerWorker exit log is unreachable after continue | rl_server/workers/trainer.py | - | provenance=independent-audit |
| R2-032 | P1 | 2 | distributed | DISCOVERED | Redis _reconnect drops connection pool and socket timeout configuration | rl_server/transport/redis_cache.py | - | provenance=independent-audit |
| R2-033 | P0 | 1 | distributed | DISCOVERED | Redis experience/gradient envelopes use arbitrary pickle deserialization | rl_server/transport/redis_cache.py,rl_server/transport/serialization.py | - | provenance=independent-audit |
| R2-034 | P1 | 2 | distributed | DISCOVERED | Redis gradient queue has no bounded capacity/backpressure | rl_server/transport/redis_cache.py,rl_server/workers/trainer.py | - | provenance=independent-audit |
| R2-035 | P0 | 1 | distributed | DISCOVERED | Redis messages lack stable message/run IDs and deduplication | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | - | provenance=independent-audit |
| R2-036 | P0 | 1 | distributed | DISCOVERED | GradsAggregator has no publisher lease/fencing token | rl_server/transport/redis_cache.py,rl_server/workers/grads_aggregator.py | - | provenance=independent-audit |
| R2-037 | P0 | 1 | distributed | DISCOVERED | Checkpoint does not persist full resume state | rl_server/utils/checkpoint.py,rl_server/entrypoints/train.py | - | provenance=independent-audit |
| R2-038 | P2 | 3 | distributed | DISCOVERED | Checkpoint save version token not normalized and timestamp has second granularity | rl_server/utils/checkpoint.py | - | provenance=independent-audit |
| R2-039 | P1 | 2 | mathematics | DISCOVERED | Calculators do not validate finite outputs/extreme ratios before emitting gradients | rl_server/algorithms/ppo/*.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | - | provenance=independent-audit |
| R2-040 | P0 | 1 | trajectories | REPRODUCED | Agent check_single_env loops only on terminated and can hang forever on time-limit truncation | rl_server/algorithms/dqn/agent.py,rl_server/algorithms/ppo/mujoco_normal.py,rl_server/algorithms/ppo/mujoco_beta.py,rl_server/algorithms/td3/mujoco_normal.py,rl_server/algorithms/sac/mujoco_normal.py | - | provenance=independent-audit |
| R2-041 | P2 | 3 | code-quality | DISCOVERED | PPO Normal gradient list/metrics use all parameters instead of trainable_parameters | rl_server/algorithms/ppo/mujoco_normal.py | - | provenance=independent-audit |
| R2-042 | P1 | 2 | atomic-updates | DISCOVERED | GradsAggregator shutdown saves pending unpublished version as if committed | rl_server/workers/grads_aggregator.py | - | provenance=independent-audit |
| R2-043 | P1 | 2 | config | DISCOVERED | Config schema validation is not wired into entrypoints | rl_server/config/schema.py,rl_server/entrypoints/*.py | - | provenance=independent-audit |
| R2-044 | P1 | 2 | distributed | DISCOVERED | Redis push_exps WATCH loop can spin forever under contention | rl_server/transport/redis_cache.py | - | provenance=independent-audit |
| R2-045 | P1 | 2 | distributed | DISCOVERED | Redis pop errors are indistinguishable from empty queue | rl_server/transport/redis_cache.py | - | provenance=independent-audit |
| R2-046 | P1 | 2 | gpu | DISCOVERED | Device/dtype propagation is inconsistent between shared model, calculators and workers | rl_server/algorithms/__init__.py,rl_server/entrypoints/train.py,rl_server/core/optim.py | - | provenance=independent-audit |
| R2-047 | P1 | 2 | trajectories | DISCOVERED | All spawned samplers/trainers receive identical fixed RNG seed | rl_server/workers/sampler.py,rl_server/workers/trainer.py,rl_server/workers/checker.py,rl_server/utils/process.py | - | provenance=independent-audit |
| R2-048 | P1 | 2 | distributed | DISCOVERED | GradsAggregator broad except loop hides repeated failures with no escalation/watchdog | rl_server/workers/grads_aggregator.py | - | provenance=independent-audit |
| R2-049 | P1 | 2 | distributed | DISCOVERED | GradsAggregator has no committed-progress watchdog/heartbeat | rl_server/workers/grads_aggregator.py | - | provenance=independent-audit |

## Gates

| Gate | Status | Evidence | Notes |
| --- | --- | --- | --- |
| A0 | PASS | .state/evidence/baseline/environment.json, .state/evidence/r2_archive/README.txt | archive blob SHA verified; HEAD/branch/worktree recorded; fresh host baseline captured |
| A1 | FAIL | .state/evidence/reproduction_r2.log | independent reproduction confirmed P0 math defects R2-001/002/010/017/019/020 |
| A2 | FAIL | .state/evidence/reproduction_r2.log | confirmed atomicity/reliability defects R2-003/004/007/011/012/016 |
| A3 | NOT_RUN | - | local CPU E2E not yet executed |
| A4 | NOT_RUN | - | MuJoCo multi-seed validation not yet executed |
| A5 | FAIL | .state/evidence/reproduction_r2.log | R2-018 confirmed: set_device does not update MODEL_CONFIG[DEVICE]; default cuda allocation unsafe on shared host |
| A6 | NOT_RUN | - | no GPU scale runs; shared host admission requires explicit lease |
