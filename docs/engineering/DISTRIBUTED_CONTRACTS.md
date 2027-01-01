# Distributed Contracts

Scope: Redis transport, gradient aggregation, worker lifecycle, checkpointing,
and durable state boundaries. Evidence is always from executed tests on this
host; historical claims are not counted as current evidence.

## 1. Version and lifecycle boundaries

We distinguish and must never collapse:

- **received**: message popped/read from transport and identified.
- **validated**: schema, version, length/shape/dtype, finiteness and lag checks pass.
- **started**: optimizer update invoked.
- **succeeded**: optimizer update returns without exception and parameters/grads remain finite.
- **committed**: local model state and committed version advance atomically.
- **published**: model snapshot and version written to Redis in one transaction.
- **acknowledged**: durable queue message removed/marked consumed after the
  success boundary it protects.

Rules:

- Failed updates never advance committed versions.
- Partial updates roll back (snapshot/restore) or fail closed.
- Publication retries never repeat optimizer steps.
- Snapshots contain consistent weights and version in one payload.
- Aggregated gradients and updated parameters remain finite.
- Duplicate messages cannot silently duplicate logical updates.
- Unauthorized or stale aggregator owners cannot publish (lease + fencing).

## 2. Redis key space (per `RL_RUN_ID` namespace)

Current keys: `<ns>:train_snapshot`, `<ns>:TRAIN_VERSION`, `<ns>:train_model`
(legacy compatibility), `<ns>:exps`, `<ns>:grads`, `<ns>:exit`.

Required hardening (tracked in R2-011..R2-014, R2-032..R2-036, R2-044/045/048/049):

- Stable `run_id` and `message_id` in every envelope; duplicate IDs are deduplicated
  at the consumer/aggregation boundary.
- Bounded queues and payload limits with explicit backpressure (no silent drop).
- `ConnectionError` propagates to the retry decorator; reconnect preserves
  pool, timeouts and auth config.
- Reliable consumption: pop to a processing list and acknowledge only after the
  protected success boundary; recover stale in-flight messages on restart.
- Publisher lease with fencing token; publication verifies ownership atomically.
- Typed empty vs error results (corruption/connection failure never looks like
  an empty queue).
- Strict, versioned tensor schema for experience/gradient payloads; arbitrary
  pickle autoloading must be removed or isolated to a trusted-only mode with
  explicit fingerprint (`weights_only=True` for model snapshots is already
  enforced).

## 3. Delivery semantics statement

Legacy Redis list transport is **best-effort** and explicitly non-durable.
After hardening, acknowledged consumption provides at-least-once delivery with
deduplication at the committed-update boundary — not exactly-once. The project
must never claim exactly-once without a proof and fault-injection evidence.

## 4. Worker package contract

- Every transition preserves observation, action, reward, next observation,
  terminated, truncated, lane/env identity, episode/sequence id, behavior
  policy version and behavior log-probability.
- Sampler envelope `sample_version` must equal the embedded behavior version.
- Workers derive independent deterministic seeds from `(run_seed, role, worker_id)`.
- Blocking calls use bounded timeouts and observe `is_exit`; shutdown is
  one-shot with bounded joins and verified exit flags.
- Checker evaluation breaks on terminated OR truncated and discards partial
  episodes cleanly on shutdown.

## 5. Checkpoint contracts

- Distinguish warm start, training resume and exact resume.
- Checkpoints persist schema/algorithm revision, source/config digest, model
  version, weights, target weights, optimizer state, temperature/counters,
  RNG state and replay policy.
- Validate compatibility before mutating live state; a failed load leaves the
  live model byte-identical.
- Atomic publication (tmp + rename), integrity checks, explicit durability and
  candidate loading/rollback.
- Version metadata is canonical int; filenames are collision-resistant.

## 6. Fault matrix

Executed fault tests must cover: update failure before/during/after apply,
commit failure, publication failure, acknowledgement failure, Redis disconnect,
duplicate message, stale fencing token, queue saturation, gradient overflow,
checkpoint corruption/missing keys/incompatible shape/interrupted write, worker
death, watchdog starvation, OOM/CPU fallback, ledger interruption and Git-ledger
divergence. Each test uses isolated owned resources (fakeredis or owned Redis
DB) — never `FLUSHALL` or shared database flushes.
