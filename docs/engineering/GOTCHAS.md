# Recovery Gotchas

Entries are deduplicated by root cause. Each entry records stable ID, source
SHA, issue IDs, invariant, reproduction, root cause, rejected hypotheses, fix,
regression test, applicability and reusable principle.

## Template

```text
### GOTCHA-XXX — <short title>
- ID / SHA / Issues:
- Invariant:
- Reproduction:
- Root cause:
- Rejected hypotheses:
- Fix:
- Regression test:
- Applicability:
- Reusable principle:
```

(Entries are appended as fixes are implemented and verified; no entry is
written before its regression test has failed on the defective baseline and
passed on the fix.)

### GOTCHA-001 — Dueling Q centering must be per state over actions
- ID / SHA / Issues: GOTCHA-001 / baseline `8c0b7e7` / R2-001
- Invariant: `Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)`; row output must not depend on other batch rows.
- Reproduction: `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests/unit/test_golden_dqn.py -q` failed 3/3 before fix (`alone=[0.19,0.76]` vs batched row `[0.07,0.64]`).
- Root cause: `advantage.mean()` in `DQNGymClassicNet.get_q_values` reduced over batch *and* action dimensions.
- Rejected hypotheses: network initialization/nondeterminism (torch seed fixed; failure deterministic); feature dependence on batch (Linear/ReLU are row-independent).
- Fix: `advantage.mean(dim=-1, keepdim=True)` in `rl_server/algorithms/dqn/network.py` (Atari head already used the correct axis).
- Regression test: `tests/unit/test_golden_dqn.py` (manual reference, unrelated-row invariance, per-row zero-mean property).
- Applicability: every Dueling head implementation and any batch-wise reduction in per-sample outputs.
- Reusable principle: assert per-sample output invariance under batch permutation/insertion before trusting any reduction axis.


### GOTCHA-002 — Device selection has two config surfaces; one was dead
- ID / SHA / Issues: GOTCHA-002 / baseline `a8a9d99` / R2-018, R2-046
- Invariant: an explicit `set_device(env, "cpu")` must place all created networks/calculators on CPU; no implicit CUDA allocation on shared hosts.
- Reproduction: `tests/unit/test_recovery_device.py` failed 6/6 propagation cases: `MODEL_CONFIG_DEVICE` changed to `cpu` while `MODEL_CONFIG['DEVICE']` stayed `cuda:3`; module defaults were `cuda:0` whenever `torch.cuda.is_available()`.
- Root cause: `set_device()` updated only `mod.MODEL_CONFIG_DEVICE`, but algorithm `__init__` reads `MODEL_CONFIG['DEVICE']`; defaults also preferred CUDA over the configured CPU default.
- Rejected hypotheses: torch device string parsing (validated separately); calculator moving after init (device was already chosen from wrong dict).
- Fix: `set_device()` updates both `MODEL_CONFIG['DEVICE']` and `MODEL_CONFIG_DEVICE`; algorithm defaults are CPU until explicitly selected.
- Regression test: `tests/unit/test_recovery_device.py` (all seven algorithm registrations + SAC CPU calculator).
- Applicability: every algorithm/worker reading device configuration; future device keys must have one authoritative source.
- Reusable principle: configuration keys read by downstream code need a single source of truth; an untested alternate key is a silent no-op.

### GOTCHA-003 — SAC soft target and squashed log-prob must share tanh Jacobian
- ID / SHA / Issues: GOTCHA-003 / baseline `f828ecd` / R2-002, R2-028
- Invariant: `y = r + gamma*(1-done)*[min(Q1',Q2') - alpha*log pi(a'|s')]` with `log pi` corrected for `a=tanh(u)`; entropy term must be omitted on termination.
- Reproduction: `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests/unit/test_golden_sac.py -q` failed: target was `3.97` (hard Bellman) instead of `1+0.99*(3-0.2*(-2))=4.366`; `get_calculate_data` log-prob was `-1.0257` vs independent `atanh`+Jacobian value `-0.8037`.
- Root cause: calculator used `get_sample_data` (action only) and omitted `-alpha * log_prob` from the target; `get_calculate_data` evaluated `Normal.log_prob` directly on squashed actions instead of the pre-tanh latent.
- Rejected hypotheses: target critic freshness (target networks already loaded/Polyak-updated); reward scaling (hand-computed expression matches exact expected value); alpha learning rate (alpha is detached in target).
- Fix: added `get_sample_with_log_prob` (rsample + tanh + Jacobian, summed over action dims); soft target subtracts `alpha * next_log_prob`; `get_calculate_data` now inverts tanh safely with Jacobian correction.
- Regression test: `tests/unit/test_golden_sac.py` (soft target, terminal no-bootstrap, Jacobian golden) plus existing `tests/unit/test_sac_calculator.py`.
- Applicability: any squashed-Gaussian policy (SAC and future variants); target and actor log-prob must use one helper to avoid drift.
- Reusable principle: when a transform maps actions, every probability/likelihood consumer must apply the exact change-of-variables term; test hand-computed tensors, not shapes.

### GOTCHA-004 — Masked distribution entropy/argmax must use the same fallback as sampling
- ID / SHA / Issues: GOTCHA-004 / baseline `d640588` / R2-017, R2-027
- Invariant: for every row, `entropy()` and `argmax()` describe the exact categorical distribution used by `sample()`/`log_prob()`, including all-masked fallback rows; gradients stay finite.
- Reproduction: `tests/unit/test_golden_microrts.py` failed on baseline: all-masked entropy `0.693147` (uniform) vs distribution entropy `0.190865`; all-masked argmax returned `0` instead of `1`; no-mask constructor raised shape mismatch.
- Root cause: `__init__` fell back to raw logits for all-masked rows, but `entropy()` replaced those rows with zeros and `argmax()` multiplied probabilities by all-false masks; `_process_masks(None)` produced an invalid empty tensor.
- Rejected hypotheses: NaN gradient origin (old log-domain fix already removed NaN); mask dtype (converted bool correctly).
- Fix: `entropy()` uses `self.logits` (post-fallback distribution) with finite-only contributions; `argmax()` falls back to unmasked probabilities for all-masked rows; `None` masks pass through; `MicroRTSAgent.__init__` calls `super().__init__()` so the checker stop hook contract exists.
- Regression test: `tests/unit/test_golden_microrts.py` (all-masked/partial entropy, fallback argmax, no-mask, agent base init).
- Applicability: every masked Categorical/multi-lane policy (MicroRTS and future action-mask envs).
- Reusable principle: when a fallback transforms inputs, all queries on the distribution must observe the transformed   distribution; never recompute a different one in a secondary method.

### GOTCHA-005 — PPO must process all T transitions and use the joint-action ratio
- ID / SHA / Issues: GOTCHA-005 / baseline `c6ce484` / R2-010, R2-020
- Invariant: continuous-action PPO ratio is `exp(sum_d logp_new - sum_d logp_old)`; GAE includes transition `T-1`, bootstraps truncation from the explicit final observation, and zeroes bootstrap on termination while severing GAE at episode boundaries.
- Reproduction: `tests/unit/test_golden_ppo.py` failed 4/4 on baseline: default `PPO_LOSS_TYPE` was `mixed` (per-dim/joint average); critic returns for `[1,100]` rewards were `[0,2]` (final reward dropped, truncation bootstrap from next episode row). The archive torch probe also captured `F.mse_loss` second arg (`t_new_values`) instead of first arg (`t_returns`), hiding the exact return value; independent test captured the correct argument.
- Root cause: GAE loop ranged over `len(deltas)=T-1`; advantages/returns allocated length `T` left last slot zero; sample format had no explicit `terminated/truncated/next_observation`, so truncation could not bootstrap from the true final observation; default objective used the nonstandard mixed ratio.
- Rejected hypotheses: value-network target computation error (values matched `V(s)=s[0]` once captured correctly); gamma/lambda sign error (hand-computed equation verified).
- Fix: added `rl_server/core/ppo_utils.py` with explicit transition parsing and all-transition GAE; updated Normal/Beta calculators to use it; default `PPO_LOSS_TYPE='prod'` (joint ratio) while keeping `mixed` as an explicit nonstandard ablation; Normal grads/metrics use `trainable_parameters`.
- Regression test: `tests/unit/test_golden_ppo.py` (joint ratio golden + truncation/termination GAE golden for Normal and Beta) and existing PPO tests.
- Applicability: PPO Normal/Beta/TD3 legacy hybrid; any rollout where final reward or truncation matters.
- Reusable principle: never allocate `T` and loop over `T-1`; propagate boundary metadata explicitly and verify with hand-computed last-step cases. A probe that captures the wrong argument of a symmetric loss can hide the defect—test equations, not implementation internals.

### GOTCHA-006 — Publish only after a successful, finite, rollback-safe update
- ID / SHA / Issues: GOTCHA-006 / baseline `de3fa26` / R2-003, R2-004, R2-005, R2-014, R2-042, R2-048
- Invariant: a version advances and is published only after `update_state` succeeds and all parameters remain finite; failed updates restore pre-update weights/optimizer state; accumulated gradients must stay finite; shutdown checkpoints the committed version and verifies save/exit writes; repeated failures escalate instead of spinning.
- Reproduction: `tests/unit/test_golden_aggregator.py` failed 6 cases on baseline: update failure still published version 1 and reported updates=1; two finite `3e38` batches overflowed to `inf` and reached update; string checkpoint version `"0"` raised `TypeError` in gradient contract; shutdown swallowed `save_model=None`/`set_exit_flag=False`; shutdown saved pending version `1` while committed version was `0`.
- Root cause: `pending_version = current+1` was assigned *before* `update_state` (exception still left pending set and next loop published); accumulation did not re-check finiteness; `gradient_batch_rejection` trusted `current_version`/`max_lag` types; shutdown lambdas ignored return values; run passed `pending_version or current` to `_shutdown`; outer except retried forever with no escalation.
- Rejected hypotheses: Redis publish atomicity (pipeline was already transactional); optimizer replay causing extra step (update raised before publish; the defect was premature pending assignment).
- Fix: snapshot model+optimizer before apply, rollback on exception/non-finite parameters, drop failed batch without version advance, escalate after 3 consecutive failures; finite-check accumulated buffer with overflow-safe numpy; validate version/lag types; normalize loaded checkpoint version to int at boundary; shutdown checks return values and saves only `current_train_version`; loop failures also escalate.
- Regression test: `tests/unit/test_golden_aggregator.py` (update failure no-publish + partial mutation rollback, overflow rejection, type validation, string checkpoint normalization, shutdown failure logging, committed-only checkpoint, loop failure escalation) plus existing gradient/aggregator tests.
- Applicability: all distributed aggregator/update services and any publish-retry state machine.
- Reusable principle: separate "update succeeded" from "version pending"; never make a commit variable visible before the operation it names succeeds. Validate externally sourced types at the boundary rather than inside comparisons.

### GOTCHA-007 — Validate the whole vector batch before committing env state; fail closed on missing overrides
- ID / SHA / Issues: GOTCHA-007 / baseline `c5db038` / R2-007, R2-008, R2-009
- Invariant: `VectorTransitionAssembler.step` is all-or-nothing across env rows; `RolloutBatch.policy_versions` in valid slots are finite non-negative integral uniform versions; an explicit missing override path raises `FileNotFoundError`.
- Reproduction: `tests/unit/test_golden_core_atomicity.py` failed 5 cases on baseline: rejected same-step batch left `current=[[10],[2]]`, `steps=[1,0]`; NaN/Inf/1.5 policy versions accepted; missing explicit override silently returned base config.
- Root cause: assembler mutated `self.current/steps/episodes` inside the per-env loop before later rows could raise; version check only used `<0`/uniqueness (NaN comparisons are false, floats equality passes); loader guarded `os.path.exists` with `and` instead of raising.
- Rejected hypotheses: final_obs lookup bug (only env1 lacked info and correctly raised); YAML merge corruption (not reached);
- Fix: two-phase assembler builds transitions + local state copies and commits only after full validation; RolloutBatch rejects non-finite/non-integral versions; `load_config` raises when `override_path` is provided and absent.
- Regression test: `tests/unit/test_golden_core_atomicity.py` plus existing `tests/v3` and config loader tests.
- Applicability: all vectorized env adapters and config entrypoints.
- Reusable principle: compute new state transactionally; mutate only after all validation. Never use floating-point comparisons as validation for non-finite values—check `isfinite` explicitly.

### GOTCHA-008 — Prevalidate checkpoints before mutation; preserve parameter dtype/device in gradients
- ID / SHA / Issues: GOTCHA-008 / baseline `1908890` / R2-015, R2-016
- Invariant: a failed checkpoint load leaves every live parameter byte-identical; `assign_gradients` produces gradients with exactly the target parameter's dtype/device and rejects shape mismatches.
- Reproduction: `tests/unit/test_golden_checkpoint_optim.py` failed 3 cases: `assign_gradients` on a float64 parameter moved float32 grad and PyTorch 2.10 rejected dtype; shape mismatch not checked; incompatible checkpoint mutated `0.weight` to ones (`sum=4`) before returning `None`.
- Root cause: `torch.as_tensor(np.asarray(grad), dtype=torch.float32)` hardcoded float32; `load_state_dict(strict=True)` copies compatible keys sequentially before raising on a later shape mismatch, and no prevalidation/backup existed.
- Rejected hypotheses: rollback not needed because `load_state_dict` is atomic (false in PyTorch); dtype mismatch benign (PyTorch now errors for float64 target).
- Fix: cast gradients to `param.dtype` on `param.device`, validate shape; `load_model` prevalidates tensor/shape compatibility for all keys and snapshots/restores state on unexpected failure before logging and returning `None`.
- Regression test: `tests/unit/test_golden_checkpoint_optim.py`, existing checkpoint/checkpoint-compat tests.
- Applicability: all model loads, legacy partial compatibility loads, gradient assignment across mixed precision/CPU-GPU.
- Reusable principle: validate every field that can fail before mutating live state; snapshot when an external library's bulk load may not be atomic. Never hardcode a dtype when the target parameter carries its own contract.

### GOTCHA-009 — Transitions carry explicit termination, truncation, final observation and behavior version
- ID / SHA / Issues: GOTCHA-009 / baseline `d4378b7` / R2-013, R2-021, R2-022, R2-025, R2-040
- Invariant: every transition stores observation, action, reward, legacy done, terminated, truncated, explicit next observation and behavior-policy version; truncation bootstraps from the final observation; sampler envelope `sample_version` equals embedded behavior version; checker terminates on terminated OR truncated and resets.
- Reproduction: `tests/unit/test_golden_trajectory_contract.py` + new SAC golden failed 10 cases on baseline: sampler relabeled envelope 9 vs embedded 3; continuous agent samples had 6 fields (5 for SAC) and overwrote final observation with reset; truncated checker looped until external stop; DQN sample had 5 fields; DQN/SAC calculators dropped the final explicit transition and used `done` (term-or-trunc) to zero bootstrap.
- Root cause: agents reset/mutated next_state before recording, emitted only legacy `done`; calculators reconstructed `next_state` by zipping consecutive states; `_put_with_exit` stamped current `TRAIN_VERSION`; continuous checker broke only on `is_done`.
- Rejected hypotheses: env.step returning reset observation (single Gymnasium env returns final observation; vector env semantics differ and are handled separately); reward truncation (not involved).
- Fix: extended sample layouts (DQN 9 fields; PPO/SAC/TD3 10 fields) with backwards-compatible parsers (`parse_dqn_samples`, `parse_sac_transition_samples`, shared `parse_transition_samples`); `Experience` carries terminated/truncated and `ExperienceBuffer.sample_transitions`; DQN/SAC targets mask only true termination; agents reset on terminated|truncated while preserving final obs; checker breaks and resets on either; sampler derives envelope version from embedded row.
- Regression test: `tests/unit/test_golden_trajectory_contract.py`, `tests/unit/test_golden_sac.py`, updated integration sample-contract assertions.
- Applicability: all algorithms/workers/off-policy replay and future V3 trajectory integration.
- Reusable principle: keep the legacy field only as a compatibility view; make the authoritative boundary identity explicit, and never reconstruct next observations from adjacent batch rows when an explicit one exists.

### GOTCHA-010 — Increment committed version only after atomic rollback-safe update; exit logs must be reachable
- ID / SHA / Issues: GOTCHA-010 / baseline `bb3ef42` / R2-029, R2-030, R2-031
- Invariant: train-loop `current_train_version` changes only after `update_state` returns finite parameters; partial mutation rolls back; repeated failures fail closed; exactly one `_suggested_lag`; trainer emits exit telemetry.
- Reproduction: `tests/unit/test_golden_train_atomicity.py` failed 5 cases: no atomic helper existed; partial update left weight mutated; non-finite update accepted; `inspect.getsource` found two `_suggested_lag` definitions; trainer exit log absent after immediate exit.
- Root cause: main loop incremented `current_train_version` before calling `update_state` and retried on the broad `except`; duplicate helper definitions shadowed each other; exit `log_info` was placed after `continue` inside the `except` block.
- Rejected hypotheses: outer broad except re-entry (fixed earlier); worker exit logging was "not needed" (hides lifecycle failure).
- Fix: shared `apply_update_atomic` in `core/optim.py` (snapshot weights+optimizer, rollback on exception/non-finite); `train._commit_optimizer_update` advances version only after success, drops batch and aborts after 3 consecutive failures; removed shadowed `_suggested_lag`; moved trainer exit log after loop.
- Regression test: `tests/unit/test_golden_train_atomicity.py`, existing shutdown/aggregator tests.
- Applicability: every training loop applying aggregated gradients; all worker lifecycle telemetry.
- Reusable principle: make version advancement a return value of a successful operation, not a pre-increment side effect; grep/lint duplicate definitions and unreachable statements during review.

### GOTCHA-011 — Redis consumption needs safe framing, processing+ACK, and retryable errors
- ID / SHA / Issues: GOTCHA-011 / baseline `9d16398` / R2-011, R2-012, R2-032, R2-033, R2-034, R2-035, R2-044, R2-045
- Invariant: ConnectionError propagates through retry (3 attempts); consumption moves messages to a processing list and requires explicit ACK; stale claims recover; messages carry stable `run_id`/`message_id`; no pickle is loaded from Redis; queues/payloads are bounded; WATCH contention retries bounded; corrupt payloads raise typed errors and are quarantined, distinct from empty.
- Reproduction: `tests/unit/test_golden_redis_reliability.py` + aggregator integration: baseline had 1 LPUSH call instead of 3 retries, destructive BRPOP with no processing list, reconnect without pool/timeouts, unsafe pickle, unbounded grads, no IDs/dedup, infinite WATCH loop, and None return for corrupt payloads. (Archive probes confirmed retry-swallow and destructive-pop independently.)
- Root cause: `push_grads` caught `Exception` before `_retry` could see `ConnectionError`; pop used `BRPOP`; `_reconnect` constructed `redis.Redis(host=...)` without pool config; payloads used `pickle.loads`; push_grads had no capacity parameter; WATCH loop was `while True`; generic exception branches returned empty-tuple sentinels.
- Rejected hypotheses: Redis transaction atomicity issue (single-key transactions were fine); fakeredis blocking semantics (reliable pop verified with fakeredis `brpoplpush`).
- Fix: versioned pickle-free `safe_dumps/safe_loads` (typed JSON + base64 ndarray, object arrays/non-str keys rejected) and 32 MiB configurable payload bound; `BRPOPLPUSH` processing list + `:inflight` hash + `ack_receipt/nack_receipt/recover_stale`; per-message `run_id`/`message_id`/timestamp and `mark_processed/is_processed` dedup; bounded `_bounded_push` with 8 WATCH retries; `RedisTransportError` for corrupt/unsafe payloads with dead-letter quarantine; `_reconnect` rebuilds pool/timeouts from config; `push_grads` re-raises ConnectionError to `_retry`; aggregator/trainer ACK after success boundary and drop duplicates.
- Regression test: `tests/unit/test_golden_redis_reliability.py`, `tests/unit/test_golden_aggregator.py::test_aggregator_acks_after_publish_and_drops_duplicate_delivery`, existing Redis/transport/trainer tests.
- Applicability: all Redis queue producers/consumers and future durable transport.
- Reusable principle: put `except Exception` outside retryable exception boundaries; a queue pop without ACK is data loss, not delivery. Decode untrusted bytes only through a strict parser—and quarantine rather than silently returning empty.

### GOTCHA-012 — TD3 must be TD3: paired targets, clipped min-Q, smoothing, delayed actor
- ID / SHA / Issues: GOTCHA-012 / baseline `97605a4` / R2-019
- Invariant: TD3 has deterministic actor `mu` + `mu_target`, twin critics `q1/q2` + target critics; target `y=r+gamma*(1-terminated)*min(Q1',Q2')` with smoothed clipped target action; actor updates every `POLICY_DELAY`; targets Polyak `tau`; target params excluded from gradient aggregation.
- Reproduction: `tests/unit/test_golden_td3.py` failed 4/4 on baseline: network lacked `q1_value/q2_value/target_* /mu_target`, had stochastic `log_std`; no `sync_targets`/`target_policy_action`; calculator used PPO GAE + single Q + value head and stepped a single optimizer every version.
- Root cause: historical module reused PPO Normal math and a single critic; names/docstrings promised TD3 behavior not implemented.
- Rejected hypotheses: just renaming modules would suffice (hidden smoke checks only shapes, but golden target/delayed checks verify actual semantics); adding a second critic without target separation (target net absent).
- Fix: rewrote `td3/mujoco_normal.py` as revision `td3-v2`: deterministic actor/targets, twin critics/targets (requires_grad False), clipped smoothed target action, exact clipped min-Q target, MSE critic loss, frozen-critic `-Q1(s,mu(s))` actor loss, separate cached critic/actor Adam optimizers, version-delayed actor step (`version % POLICY_DELAY == 0`), Polyak updates, strict boundary parsing, all-transition replay; updated TD3 smoke test to use `trainable_parameters` (targets excluded like SAC).
- Regression test: `tests/unit/test_golden_td3.py`, TD3 smoke tests, trajectory contract tests.
- Applicability: TD3 algorithm and any future TD3-like off-policy variant; checkpoints from the old hybrid revision are structurally incompatible and must not be silently treated as TD3-v2.
- Reusable principle: structure tests that only check shapes can pass a completely wrong algorithm; assert target equations and update scheduling with hand-computed goldens. Pair every algorithm module with an explicit revision identifier.

### GOTCHA-013 — Model publication needs a lease plus monotonic fencing token
- ID / SHA / Issues: GOTCHA-013 / baseline `4babdbc` / R2-036
- Invariant: only the current lease owner holding the current fencing token can publish `train_snapshot`/`TRAIN_VERSION`; stale/reassigned publishers fail closed; lease is renewed before expiry.
- Reproduction: `tests/unit/test_golden_publisher_fencing.py` failed 3 cases baseline: no `acquire/renew/release_publisher_lease`; `set_train_version_model` had no fencing path; aggregator published with only `(version, model)` and on lost renew looped; stale token overwrite possible.
- Root cause: publication transaction protected weights+version consistency but had no ownership/epoch; no lease key/fencing counter existed.
- Rejected hypotheses: Redis single-key pipeline sufficient (it prevents torn snapshots but not two authorized writers); timestamp ordering (clock skew/false ties).
- Fix: Redis `acquire_publisher_lease` (`SET NX PX`) + `INCR` fencing counter; `renew/release` verify owner+token via WATCH; `set_train_version_model(..., lease_owner, fencing_token)` re-validates owner+token inside WATCH before transactional snapshot/version write and records fencing metadata; aggregator acquires lease at init, renews at TTL/3, fails closed to shutdown on loss or `fenced_out`, and releases on shutdown; split-brain test proves stale token cannot publish or read new version.
- Regression test: `tests/unit/test_golden_publisher_fencing.py`, existing aggregator/workers/production Redis tests.
- Applicability: all model publishers/aggregators; design is cooperative software fencing, not hardware exclusivity.
- Reusable principle: mutual exclusion needs both a time-bounded lease and a monotonic epoch checked in the same atomic publication transaction; checking ownership only at startup is a TOCTOU bug.

### GOTCHA-014 — Exact resume needs full state in a safe blob plus metadata compatibility gate
- ID / SHA / Issues: GOTCHA-014 / baseline `ef4d80e` / R2-037, R2-038
- Invariant: checkpoint version is canonical non-negative int; filenames never collide within a second; checkpoint saves optimizer moments, CPU/(initialized) CUDA RNG, counters, replay policy, algorithm revision, config digest, source SHA atomically/durably; incompatible or corrupt checkpoints fail before mutating live model; legacy checkpoints remain warm-startable; disk-full cleans tmp.
- Reproduction: `tests/unit/test_golden_checkpoint_resume.py` failed on baseline: no `collect_resume_state`/`load_model_with_resume`/compatibility errors; `load_model` returned `'1'` string; two same-second saves shared timestamp granularity; optimizer/RNG/counters absent.
- Root cause: checkpoint only stored `state_dict`/`version`/`timestamp`; version was persisted/returned as raw str; timestamp format `%Y%m%d%H%M%S`; load had no metadata validation and no safe resume blob.
- Rejected hypotheses: relying on `torch.save` RNG was unnecessary (weights-only load cannot safely unpickle arbitrary numpy/RNG objects; encoded explicitly via `safe_dumps`); version coercion at every consumer was enough. (Boundary coercion was already added in aggregator R2-005, but canonical version still required for exact API.)
- Fix: new `utils/resume_state.py` captures/restores cached Adam and MicroRTS optimizer states (parameter-name validated, tensor-encoded via pickle-free safe serializer), Python/NumPy/Torch RNG; `checkpoint.py` writes schema v2 with metadata + `resume_blob`, microsecond filenames + collision bump, tmp fsync + `os.replace` + dir fsync, broad failure cleanup; `load_model_with_resume` validates revision/config/source metadata and exact-mode presence before loading, prevalidates shapes, snapshots model+optimizers and rolls back on resume failure; train.py supports `--resume-mode warm|resume|exact` and saves full resume state; aggregator saves resume state too.
- Regression test: `tests/unit/test_golden_checkpoint_resume.py` (version int, collision, exact weights/optimizer/RNG/counters/policy, incompatible metadata no mutation, corrupt blob fail closed, legacy warm start, disk exhaustion cleanup), updated existing checkpoint/integration tests.
- Applicability: all checkpoint writers/loaders and future resume tooling.
- Reusable principle: resume is a compatibility contract, not just `load_state_dict`; validate metadata and shapes before mutation, encode auxiliary state through a safe format, and sync/atomic-rename for durability.

### GOTCHA-015 — Target sync belongs to global version; exploration belongs to each environment
- ID / SHA / Issues: GOTCHA-015 / baseline `073b2bb` / R2-023, R2-024, R2-041
- Invariant: DQN target network initializes from the shared model and synchronizes on committed global version multiples (`TRAIN_VERSION % target_interval == 0`), never on a local trainer counter; epsilon-greedy draws an independent exploration mask per environment; gradient lists iterate `trainable_parameters` in order.
- Reproduction: `tests/unit/test_golden_dqn_controls.py` failed baseline: target_net was random and synced on local call #0 regardless version; scalar `np.random.random()` made `[0,0]` under per-row mask `[0.1,0.9]`; PPO frozen-parameter case violated length contract (already repaired in R2-010 commit, pinned here).
- Root cause: per-trainer `update_version` incremented per batch; `if np.random.random() > self.epsilon` chose mode for entire batch; PPO iterated `parameters()` instead of trainable contract.
- Rejected hypotheses: target staleness acceptable because "10 batches is roughly 10 versions" (false with multiple trainers or batch gradients); marginal vs joint epsilon distribution equivalent (correlation differs, and shared RNG couples lanes).
- Fix: DQN classic/Atari targets initialized from share model and synced when global `train_version % version_diff == 0`; DQN classic/Atari explore with per-state random mask; Atari grads use `trainable_parameters`; PPO Normal already migrated.
- Regression test: `tests/unit/test_golden_dqn_controls.py`, existing DQN tests.
- Applicability: all off-policy target networks and batched action selectors.
- Reusable principle: scheduling keyed to worker-local counters drifts under concurrency—use a global monotonic version. Vectorize exploration as per-row randomness, not one global coin flip.

### GOTCHA-016 — MicroRTS GAE also must process T transitions and emit metrics
- ID / SHA / Issues: GOTCHA-016 / baseline `292420a` / R2-026
- Invariant: MicroRTS GAE covers all transitions, bootstraps explicit next observations (legacy rows treat final as terminal), clips ratio exponents for stability, and writes `policy_loss/value_loss/entropy/gradient_norm` to `trainer_metrics`; grads align with `trainable_parameters`.
- Reproduction: `tests/unit/test_golden_microrts_gae.py` failed baseline: `model_dict['trainer_metrics']` was absent and loop excluded last transition (`returns[-1]=0`), so `value_loss` did not match independent `(1+gamma*lam*100,100)` golden.
- Root cause: copied PPO loop range `range(len_samples-1)` with trailing zero return, and no metrics assignment; agent sample layout had no explicit `next_observation/terminated/truncated`.
- Rejected hypotheses: masked log-prob handling (already fixed in R2-017 and preserved via floor clamp); reward tensor shape (flattened scalar matches).
- Fix: extended MicroRTS sample layout `[state, action, reward, mask, done, log_prob, version, terminated, truncated, next_observation, behavior_version]`; calculator computes next values on explicit next observations (or shifted states for legacy), `compute_gae_tensors` over all T, ratio exponent clamp, grads over `trainable_parameters`, and full trainer metrics.
- Regression test: `tests/unit/test_golden_microrts_gae.py`, existing masked categorical/config tests.
- Applicability: MicroRTS PPO and multi-lane masked policies; any legacy sample batch compatibility.
- Reusable principle: keep all-transition GAE in one shared helper so each algorithm cannot reintroduce the trailing-zero bug; assert metrics exist because missing metrics hide training failure.

### GOTCHA-017 — Clamp/fail closed on extreme ratios and validate every emitted gradient
- ID / SHA / Issues: GOTCHA-017 / baseline `7df9e83` / R2-039
- Invariant: a calculator either returns all-finite gradients covering every trainable parameter or raises `FloatingPointError`; PPO ratio exponent is clamped only after non-finite log-prob differences are rejected; NaN/Inf losses/gradients never leave the worker.
- Reproduction: `tests/unit/test_golden_numerics.py` failed 5 cases baseline: old log-prob `-100` produced `inf` ratio/grads; NaN log-probs/targets produced non-finite grads without raising; no `validate_finite_gradients` helper existed.
- Root cause: raw `torch.exp(new-old)` on unbounded differences; no finite checks on loss/target/gradient before returning; mocked tests previously allowed `None` grads to pass silently.
- Rejected hypotheses: downstream gradient contract would catch it (it catches at aggregation, but worker already wasted work and emitted non-finite arrays/metrics; fail closed earlier is required); clamping non-finite log-probs (would hide corruption—must raise).
- Fix: `safe_log_ratio` rejects non-finite differences then clamps exponent to `[-100, 20]`; all calculators (PPO Normal/Beta, MicroRTS, SAC, TD3, DQN classic/Atari) check loss/target finiteness and call `validate_finite_gradients` (None or NaN/Inf -> `FloatingPointError`); golden mocks updated to connect zero-value base to all params so contract stays strict.
- Regression test: `tests/unit/test_golden_numerics.py` plus all algorithm goldens/smoke tests.
- Applicability: every gradient-producing calculator and worker boundary.
- Reusable principle: numerical guards must distinguish "corrupt non-finite" (fail closed) from "extreme but finite" (stable clamp). Validate output completeness finiteness at the producer so contracts never rely solely on consumer rejection.

### GOTCHA-018 — Validate config schema at every entrypoint before constructing runtime state
- ID / SHA / Issues: GOTCHA-018 / baseline `e718a9d` / R2-043
- Invariant: `train/sample/grads/trainer/check` call `validate_config` immediately after loading YAML, before logging/Redis/worker/adapter construction; invalid config raises `ValueError`.
- Reproduction: `tests/unit/test_golden_config_wiring.py` failed baseline: entrypoints accepted config missing `training.num_samplers/num_trainers` and proceeded into runtime setup.
- Root cause: `config/schema.py` existed but no entrypoint imported/called it.
- Rejected hypotheses: loader interpolation/merge was sufficient validation (it validates syntax/env substitution, not required sections/keys).
- Fix: all five entrypoints import `validate_config` and call it right after `load_config`; added `trainer.parse_args()` for consistent testable CLI parsing; updated sample-entrypoint test fixtures to valid schema.
- Regression test: `tests/unit/test_golden_config_wiring.py` (all entrypoints reject invalid schema), existing config/sample tests.
- Applicability: every CLI/YAML entrypoint.
- Reusable principle: fail closed at the boundary where external configuration enters; a validator that is never called is dead code.

### GOTCHA-019 — Device choice must propagate to constructed nets, workers, agents and calculators
- ID / SHA / Issues: GOTCHA-019 / baseline `870bf4d` / R2-046
- Invariant: `create_net` returns parameters on the configured module device; `RL_SERVER_DEVICE` exports the lead's choice to spawned workers and overrides default child module config; every agent moves observations to its network device; calculators move their local network before loading state and create tensors on that device; optimizer state follows parameter dtype/device.
- Reproduction: `tests/unit/test_golden_device_propagation.py` failed baseline: `create_net` left params on CPU when module config was `meta`; env override ignored; DQN agent fed CPU tensors to a meta-device net. (GPU not allocated: shared host; validated with `meta` device semantics.)
- Root cause: `set_device` only mutated globals; `create_net` never called `.to(device)`; spawn children re-imported modules with default CPU; agents hard-coded CPU tensors; PPO/SAC loaded state dict before moving local nets.
- Rejected hypotheses: CPU defaults were sufficient because host is shared (GPU correctness requires code path to honor config when a safe device is admitted); only calculators needed device (main model and agents must agree to avoid device mismatch).
- Fix: `algorithms._apply_device_configuration` resolves env/config and moves created net; `train.py` exports `RL_SERVER_DEVICE`; `create_calculate` applies env before construction; `AlgoBaseAgent._net_device()` feeds agent tensors; calculators move-before-load and allocate tensors on device; DQN/MicroRTS agents use net device.
- Regression test: `tests/unit/test_golden_device_propagation.py`, `test_recovery_device.py`, DQN/trajectory goldens.
- Applicability: all algorithms, entrypoints and spawned worker processes.
- Reusable principle: a configuration knob that is never applied at the construction boundary is theater; device is part of the data contract between model, inputs and optimizer state.

### GOTCHA-020 — Derive worker seeds from (run_seed, role, worker_id), never default-seed every process
- ID / SHA / Issues: GOTCHA-020 / baseline `28a7707` / R2-047
- Invariant: `setup_seed(role,worker_id)` derives a deterministic independent seed from `RL_SERVER_SEED` (default `1970010101`) via SHA-256 of `run:role:id`; sampler id, trainer id and checker get distinct seeds; main entrypoints honor the same run seed.
- Reproduction: `tests/unit/test_golden_worker_seeds.py` failed baseline: `derive_worker_seed` absent; all worker `process_function` called `setup_seed()` with identical default seed.
- Root cause: per-process seed reset ignored worker identity, so parallel samplers/trainers produced correlated streams and different worker counts changed exploration.
- Rejected hypotheses: global seed was fine for reproducibility (reproducibility requires deterministic per-identity derivation, otherwise adding a worker changes all streams); using PID as seed (non-reproducible).
- Fix: `process.py` adds `DEFAULT_SEED`, `get_run_seed`, `derive_worker_seed`, and `setup_seed(None)` resolves env run seed; sampler/trainer/checker pass `derive_worker_seed(role, id)`.
- Regression test: `tests/unit/test_golden_worker_seeds.py`, `test_utils.py`, existing entrypoint/train atomicity tests.
- Applicability: every spawned worker and seeded entrypoint.
- Reusable principle: seed is a function of stable coordinates (run, component, identity), not process-local mutable state.

### GOTCHA-021 — Liveness needs committed-progress evidence, not just a running loop
- ID / SHA / Issues: GOTCHA-021 / baseline `e1537d3` / R2-049
- Invariant: aggregator publishes an expiring structured heartbeat (`committed_version`, `updates`, `accepted`, `rejected`, `failed_updates`, `last_commit_time`, `timestamp`, owner id) whose TTL exceeds the heartbeat interval; if no successful model publish occurs within `stall_timeout`, it logs, shuts down (checkpointing only the committed version) and raises `RuntimeError`; uncommitted pending versions never advance committed version.
- Reproduction: `tests/unit/test_golden_aggregator_watchdog.py` failed baseline: `RedisCache.set_heartbeat/get_heartbeat` absent; stalled loop spun until 30s pytest timeout instead of failing closed.
- Root cause: loop only logged throttled progress locally; no machine-readable heartbeat, and no timeout on absence of publish success.
- Rejected hypotheses: local logs suffice (external monitors/other processes cannot query them); treating accepted gradient batches as progress (only committed published versions count—failed update/publish retries must not reset stall clock).
- Fix: `RedisCache.set_heartbeat/get_heartbeat` with safe payload and expiry; aggregator writes initial and periodic heartbeat; updates `last_commit_time` only on successful publication; stall watchdog fails closed via `_shutdown(current_train_version)` and raises.
- Regression test: `tests/unit/test_golden_aggregator_watchdog.py`, existing aggregator/fencing/redis reliability tests.
- Applicability: aggregator loop and any external orchestrator watching training liveness.
- Reusable principle: heartbeat must carry the monotonic committed state and expire; watchdog resets only on real commit, never on activity.

### GOTCHA-022 — Hard-coded environment identifiers make scientific validation unreproducible
- ID / SHA / Issues: GOTCHA-022 / baseline `4b8144f` / R2-050
- Invariant: each MuJoCo module selects its env from `RL_MUJOCO_ENV` (default unchanged), rejects unknown names with `ValueError`, includes all five supported envs (`Swimmer-v4`, `InvertedPendulum-v4`, `Hopper-v4`, `HalfCheetah-v4`, `Ant-v4`), and derives `MODEL_CONFIG['OBS_SPACE']`/`ACTION_SHAPE` from the selected env dims.
- Reproduction: `tests/unit/test_golden_mujoco_env_selection.py` failed baseline 12 cases: env var ignored; `InvertedPendulum` KeyError; invalid override silently ignored; config shapes stayed fixed `(8,)`/`(6,)`.
- Root cause: module-global literal `current_env_name` and static shape constants; only `run_ppo_swimmer.py` monkey-patched the module by hand.
- Rejected hypotheses: "default envs are enough" (contract requires multi-env validation and qualified v4 IDs); silently falling back on invalid name (would hide typos).
- Fix: add `InvertedPendulum` mapping and `_select_env` fail-closed selector reading `RL_MUJOCO_ENV`; set `MODEL_CONFIG` spaces/shapes from selected env.
- Regression test: `tests/unit/test_golden_mujoco_env_selection.py`, PPO/SAC smoke/unit tests.
- Applicability: all MuJoCo algorithms and experiment scripts.
- Reusable principle: environment identity is configuration that must be explicit, validated, and consistent with network/config dimensions.

### GOTCHA-023 — Failure paths must nack/recover, restore flags, and preserve exception context
- ID / SHA / Issues: GOTCHA-023 / baseline `6047f30` / R2-051, R2-052, R2-053
- Invariant: (a) RedisTrainer returns failed experience messages via `nack_receipt`, calls `recover_stale('exps')` at startup and periodically, and forwards `queues.len_grads_queue` as `push_grads(max_queue_size=...)`; (b) SAC/TD3 restore critic `requires_grad` in `finally` even when actor loss is non-finite; (c) every algorithm exposes a distinct explicit `ALGORITHM_REVISION`; (d) `_retry` logs the final failure inside the active `except` block; (e) optional Redis/transport YAML keys plumb through `build_connection_config`; (f) PPO missing-key fallback matches default `prod`; (g) aggregator acks the first non-finite branch too.
- Reproduction: independent review + `tests/unit/test_golden_review_fixes.py` failed baseline: exceptions left exps in `processing`/`inflight` forever; grads queue push had no max size; non-finite actor loss left critics frozen; 6/7 revisions returned `r1`; retry log saw no active exception; optional knobs dropped; first non-finite gradient didn't ack receipt.
- Root cause: success-path-only cleanup, dead config fields, implicit defaults, and logging outside exception scope.
- Rejected hypotheses: "stale recovery only needs grads" (exps consume path has same failure); "critic flags recover on next batch" (frozen flags change trainable_parameters length and poison every later batch); "r1 is fine for compatibility" (SAC/TD3 checkpoint schemas changed and expected_revision cannot detect old state).
- Fix: try/except nack in `RedisTrainer.run_once`, startup + periodic `recover_stale_exps`, bounded push via config; try/finally around critic freeze; explicit revisions `dqn-classic-v2/dqn-atari-v2/ppo-normal-v2/ppo-beta-v2/microrts-v2/sac-v2` (TD3 `td3-v2`); `build_connection_config` shared by sample/trainer/grads; retry log inside except; PPO fallback `prod`; first-nonfinite ack.
- Regression test: `tests/unit/test_golden_review_fixes.py` plus `test_redis_trainer.py`, golden SAC/TD3/PPO/checkpoint suites; full pytest 377 passed.
- Applicability: distributed trainer/aggregator failure paths, SAC/TD3 calculator exceptions, checkpoint compatibility, entrypoint config parsing.
- Reusable principle: every state transition needs a failure-path inverse; exception handlers must restore invariant flags; config plumbing and compatibility identifiers must be explicit and tested, not assumed.

### GOTCHA-024 — Type-checking `scripts/` needs explicit package bases, not a duplicated module
- ID / SHA / Issues: GOTCHA-024 / V3.0 base `619a991` / V3-003
- Invariant: `mypy` with `mypy.ini` must check all configured files and report real type errors; duplicate-module configuration errors must be fixed in config rather than hidden.
- Reproduction: `.venv-tools/bin/mypy` with original `mypy.ini` exited 2 with `Source file found twice under different module names: "recovery_state" and "scripts.recovery_state"` and never checked the remaining files.
- Root cause: `scripts/` has no `__init__.py` and several scripts insert repo root into `sys.path` then import `scripts.*`; mypy resolved the same file under both top-level and package names.
- Rejected hypotheses: adding `# type: ignore` to the error (invalid: configuration error, not a line type error); dropping `scripts` from `files` (would hide the toolchain gate).
- Fix: set `explicit_package_bases = True` in `mypy.ini`; exposed 15 real errors (3 in `redis_cache.py`, 2 in `process.py`, 7 in `mujoco_validation.py`, 1 each in `resume_state.py`, `recovery_state.py`, `reproduce_r2_findings.py`), all fixed with real annotations/Optional types and safe dtype narrowing; zero `type: ignore` added.
- Regression test: `scripts/run_checks.py typecheck` (and `.venv-tools/bin/mypy`) -> `Success: no issues found in 31 source files`.
- Applicability: any repository mixing root-level scripts with a package directory and sys.path bootstraps.
- Reusable principle: fix type-checker configuration so it can analyze the full configured surface; never shrink the checked file set or suppress errors to make a gate green.

### GOTCHA-025 — Rollback snapshots are dominated by generic deepcopy; measure before optimizing hot paths
- ID / SHA / Issues: GOTCHA-025 / V3.0 base `619a991` / V3-011
- Invariant: `snapshot_training_state` must return an isolated copy of model weights and cached optimizer moments so rollback restores exact pre-update state; the snapshot fast path must not alias live optimizer tensors.
- Reproduction: profiling `apply_update_atomic` showed 1.276 ms/call, of which 0.61 ms was `copy.deepcopy(optimizer.state_dict())`; `optimizer.state_dict()` itself was 0.009 ms and manual tensor/container clone was 0.07 ms.
- Root cause: Python `copy.deepcopy` recursively dispatches over every dict/list/tensor entry in Adam's state dict; tensors only needed `detach().clone()`.
- Rejected hypotheses: the optimizer step itself was slow (0.43 ms measured separately); model state clone was dominant (0.05 ms); skipping rollback snapshot was acceptable (violates atomic-update contract).
- Fix: added `_clone_state_value` (tensor detach+clone, recursive dict/list/tuple, immutable scalar passthrough, generic deepcopy fallback) and used it in `snapshot_training_state`; 1.276 -> 0.707 ms (1.80x).
- Regression test: `tests/unit/test_golden_checkpoint_optim.py::test_snapshot_training_state_fast_clone_is_isolated_and_restorable` plus existing checkpoint/aggregator/train-atomicity suites.
- Applicability: any rollback/snapshot helper over optimizer state in the training loop or aggregator.
- Reusable principle: profile the component before optimizing; replace generic deepcopy of known tensor trees with explicit clones while keeping a fallback for unknown types, and prove isolation with a regression test.


### GOTCHA-026 — Isolated type-check venv can hide dependency-typed errors that CI sees
- ID / SHA / Issues: GOTCHA-026 / V3.0 CI fix `a1bff0d` / V3-014, V3-015
- Invariant: `mypy` must pass both in the pinned isolated toolchain and with the runtime dependencies installed (CI Python 3.11 environment), with zero `type: ignore` and zero `redundant-cast` errors under `warn_redundant_casts`.
- Reproduction: GitHub Actions run `53184003678` failed `Independent evaluation` with 12 typecheck errors (`redis_cache.py` safe_loads/bytes-lrem, `optim.py` dynamic update_state, `resume_state.py` dynamic train_optim assignment, `mujoco_validation.py` Box bounds/ndarray types), while local `.venv-tools/bin/mypy` reported 0 because the isolated venv had no redis/torch/gymnasium/numpy packages and `ignore_missing_imports = True` made those imports `Any`. After fixing those, CI run `53184853624` flagged 2 redundant casts on sync redis stubs that local dependency-aware mypy had required.
- Root cause: mypy resolves third-party stubs from the interpreter/site-packages it runs with; `.venv-tools` contained only mypy, so it never checked dependency-typed code paths. The redis-py sync/async stub unions also differ across environments.
- Rejected hypotheses: disabling `warn_redundant_casts` (would hide the mismatch); removing `scripts` or suppressing errors with `# type: ignore` (forbidden by contract); changing runtime bytes payloads to str (would corrupt binary safe payload transport/deadletter).
- Fix: run local mypy against runtime dependencies (`mypy --python-executable /usr/bin/python3`) in addition to the isolated run; widen `safe_loads` annotation to accept `str|bytes|bytearray` (it already handled str at runtime); use `redis.execute_command` for byte LREM/LPUSH, string heartbeat claim timestamps, `getattr`/`setattr` for dynamic model hooks, `gymnasium.spaces.Box` validation in `mujoco_validation.py`, typed local ndarray/total_grads variables, and `cast(Any, ...)` only at the sync redis boundary where stubs expose sync/async unions.
- Regression test: `.venv-tools/bin/mypy` and `.venv-tools/bin/mypy --python-executable /usr/bin/python3` both `Success: no issues found in 31 source files`; ruff 0; full pytest 382 passed; CI run `53185299337` green.
- Applicability: any repo whose lint/typecheck tooling is installed in an isolated venv while runtime dependencies live elsewhere, especially with `ignore_missing_imports = True`.
- Reusable principle: an isolated tool venv without runtime dependencies silently weakens type checking; validate the gate in the same dependency environment as CI and keep boundary casts narrow and explained.
