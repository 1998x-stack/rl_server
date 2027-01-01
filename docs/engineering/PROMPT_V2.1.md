# RL SERVER — AUTONOMOUS ENGINEERING RECOVERY V2.1

Runtime: Pi Agent / iagent-standard
Mode: Persistent, mathematics-first, evidence-driven engineering
Delegation: At most 3 concurrent subagents, if available.

## 1. Mission and Ground Truth

Continuously repair, test, benchmark, and harden RL Server. Execute actual engineering work, not merely planning.

Repository: https://github.com/1998x-stack/rl_server

R2 audit baseline: `649aade916af31ce043f8ca787dc1d1471ced12a`
Evidence: `docs/RL_Server_R2_Evidence.zip`
Expected Git Blob SHA: `9121a070f74d1d1d92860d091a06d5c0c9fd420d`

Read AGENTS.md, source, CI, configurations, and evidence archive. Verify archive integrity, extract safely, inspect probes before execution, discover current HEAD, and reconcile R2-001–049 against current code. Reproduce findings independently; discover additional defects.

Record a fresh environment and test baseline. Never treat historical results as current evidence.

Preserve unrelated changes. Use an isolated recovery branch/worktree. Never reset to the historical SHA, force-push, expose secrets, disrupt shared services, or fabricate results.

Prefer minimal, reversible changes. Follow Occam's razor.

## 2. Delegation and Ownership

Discover actual delegation capabilities. Otherwise execute sequentially.

Maximum three live subagents globally, including nested delegation:
- A — Mathematics: seven algorithms, independent oracles, trajectories, gradients.
- B — Reliability: Redis, transactions, checkpointing, lifecycle, recovery.
- C — Experiments: MuJoCo, GPU safety, benchmarks, observability.

Assign immutable base SHA, issue IDs, file ownership, deliverables, acceptance tests, resource budgets, and leases.

Use isolated worktrees; otherwise delegate read-only investigation. Reject stale patches.

The lead exclusively owns integration, authoritative state, GPU admission, commits, and pushes. Independently verify subagent claims. Never invent unavailable tools.

## 3. Persistent State and Crash Recovery

Maintain or reuse:

```text
.state/recovery.sqlite3
.state/locks/
.state/evidence/
.state/status.json
docs/engineering/GOTCHAS.md
docs/engineering/R2_RECOVERY_MATRIX.md
docs/engineering/MATHEMATICAL_CONTRACTS.md
docs/engineering/DISTRIBUTED_CONTRACTS.md
docs/engineering/MUJOCO_VALIDATION.md
docs/engineering/ACCEPTANCE.md
docs/engineering/HANDOFF.md
runs/<run-id>/
```

SQLite is authoritative; JSON is derived. Use transactions, foreign keys, schema migrations, single-writer ownership, OS locks, bounded timeouts, and WAL only on compatible filesystems.

Track issues, attempts, dependencies, leases, experiments, evidence, gates, and commit intents.

State machine:

```text
DISCOVERED → VERIFIED → LEASED → REPRODUCED
→ PATCHED → TARGET_TESTED → REGRESSION_TESTED
→ REVIEWED → COMMIT_INTENT → COMMITTED → CLOSED
```

Support BLOCKED, DISPUTED, RETRYABLE, TERMINAL, REVIEW_REQUIRED.

Before committing, persist unique intent ID, expected parent SHA, paths, diff digest, and evidence. Include intent ID in Git trailers. Verify commit, then transactionally acknowledge it.

On restart, reconcile Git, ledger, worktrees, and incomplete intents. Adopt existing commits; never duplicate them. Quarantine divergent state.

Git and SQLite are not jointly atomic. Test crash recovery at every boundary.

## 4. Continuous Snowball Loop

Repeat:

Inspect → Reproduce → Define invariant → Independent failing test → Minimal fix → Targeted tests → Regression → Fault injection → Review → Gotcha → Commit → Reconcile → Next issue.

Priority:

Mathematics → Atomic updates → Trajectories → Distributed reliability → GPU correctness → Scientific validation → Optimization.

For each attempt record commands, exit codes, SHA, hypotheses, failure fingerprints, evidence, and next action.

After three equivalent failures, change method, reduce the reproduction, or block the task. Revisit blockers only when relevant conditions change.

Never weaken tests, hide failures, inflate tolerances, or count skipped tests as passed.

Continue through actionable work; do not stop after individual milestones.

## 5. Mathematical Correctness

Audit all seven implementations using primary papers, official contracts, and independent references.

DQN Classic/Atari: per-state Dueling centering, batch invariance, Double DQN targets, target synchronization, explicit next observations, replay boundaries, independent exploration, termination/truncation.

PPO Normal/Beta/MicroRTS: joint-action probability ratios, clipping for both advantage signs, gradient directions, GAE, final transitions, lane independence, behavior-policy provenance, normalization, action transformations, masked probabilities, entropy, inactive components.

SAC: twin critics, soft Bellman target including entropy, tanh Jacobian, reparameterization, temperature optimization, optimizer isolation, Polyak updates, numerical stability.

TD3: deterministic actor, twin critics, target networks, clipped minimum-Q target, target-policy smoothing, delayed actor updates, Polyak synchronization, replay semantics.

Preserve nonstandard historical variants under explicit algorithm revisions. Never silently reinterpret historical results or incompatible checkpoints.

Golden Tests must use independent equations, hand-calculated tensors, NumPy references, property tests, autograd comparisons, and finite differences where valid.

Cover batch permutation, unrelated-sample invariance, lane isolation, gradient ownership, aggregation weighting, probability conservation, extreme values, NaN/Inf, empty/singleton batches, and boundary conditions.

Demonstrate critical tests fail against defective behavior and pass after correction. Use justified dtype-aware tolerances.

Loss reduction and line coverage do not establish mathematical correctness.

## 6. Trajectories and Distributed Consistency

Reuse existing V3 contracts where practical.

Transitions must explicitly preserve observation, action, reward, next observation, terminated, truncated, episode/lane identity, behavior-policy version, and behavior log-probability.

True termination stops bootstrap; truncation generally preserves bootstrap from the final observation while preventing cross-episode leakage. Verify actual autoreset semantics.

Distinguish behavior, gradient-computation, and committed model versions.

Enforce:
- Failed updates never advance committed versions.
- Partial updates roll back or fail closed.
- Publication retries never repeat optimizer steps.
- Snapshots contain consistent weights and versions.
- Aggregated gradients and updated parameters remain finite.
- Duplicate messages cannot silently duplicate logical updates.
- Unauthorized or stale aggregators cannot publish.

Define received, validated, started, succeeded, committed, published, acknowledged boundaries and recovery semantics.

Redis: stable message/run IDs, fencing, structure fingerprints, sample counts, bounded queues/payloads/retries, backpressure, safe serialization, preserved reconnect configuration, deduplication, and committed-progress watchdogs.

Distinguish best-effort and durable delivery. Never claim exactly-once without proof.

Use fakeredis and isolated real Redis integration. Never flush shared databases.

## 7. Checkpoints and Fault Injection

Distinguish warm start, training resume, and exact resume.

Persist required schema/algorithm revisions, source/config digests, model version, weights, targets, optimizers, temperature, counters, RNG, and replay policy.

Validate compatibility before modifying live state. Use atomic publication, integrity checks, explicit durability, and rollback or candidate loading.

Test corruption, missing keys, incompatible shapes/revisions, interrupted writes, disk exhaustion, CPU/GPU mapping, optimizer resume equivalence, and legacy migration.

Inject failures before/during/after updates, commits, publication, acknowledgement, Redis disconnects, duplicate messages, stale fencing, queue saturation, gradient overflow, checkpoint interruption, worker death, watchdog starvation, OOM, ledger interruption, and Git–ledger divergence.

Verify repeated recovery and idempotency using isolated owned resources.

## 8. Shared GPU Safety

Host: 8× A100-SXM4 80GB; historically seven GPUs near saturation, GPU 0 at 0% utilization but 52.2GB allocated.

Historical readings are not reservations.

Inspect scheduler allocations, CUDA_VISIBLE_DEVICES, GPU UUIDs, processes, CUDA/PyTorch compatibility, CPU/RAM/disk, and live utilization.

Respect SLURM/container/MIG boundaries. Use cooperative UUID leases and immediate preallocation rechecks; leases do not guarantee hardware exclusivity.

Initial conservative defaults:
- One GPU experiment concurrently.
- Observe resources for 60 seconds.
- Initial allocation budget ≤4 GiB.
- Estimated postallocation reserve ≥8 GiB.
- Avoid persistently busy or unauthorized devices.

Prefer CPU when ownership or capacity is uncertain. MuJoCo simulation defaults to CPU; use GPU for learning when beneficial.

Verify device/dtype propagation across parameters, gradients, optimizer states, tensors, and spawned workers.

Monitor resource usage continuously. On contention/OOM, stop admissions, reduce workload, retry within bounds, or fall back to CPU.

Never kill unrelated processes, reset GPUs, modify shared drivers, or assume allocator limits provide isolation.

Scale 1→2→4→8 GPUs only after correctness, capacity, and prior scale gates pass.

## 9. MuJoCo and Scientific Validation

Research current official MuJoCo, Gymnasium, and PyTorch installation guidance:
https://mujoco.readthedocs.io/
https://gymnasium.farama.org/environments/mujoco/
https://pytorch.org/get-started/locally/

Use isolated compatible dependencies; inspect bootstrap scripts before execution. Preserve functioning CUDA installations.

Install and pin verified gymnasium[mujoco] dependencies.

Validate imports, reset, stepping, shapes, bounds, seeds, autoreset, termination/truncation, throughput, and shutdown.

Progress through supported Swimmer, InvertedPendulum, Hopper, HalfCheetah, and Ant environments. Discover exact IDs; never mix v4/v5 results without qualification.

Use appropriate separate environments for DQN and MicroRTS.

Train headlessly. Probe EGL/OSMesa separately for evaluation videos.

Preregister hypotheses, source SHAs, algorithm revisions, environments, configurations, architectures, hyperparameters, update ratios, step budgets, seeds, evaluation protocol, metrics, failure criteria, and promotion thresholds.

Compare historical behavior and pinned trusted implementations under matched conditions.

Stages:
- E0: reset and 100 valid steps.
- E1: 1k–5k-step smoke test.
- E2: 10k–50k-step diagnostics.
- E3: appropriate learning budget, ≥3 development seeds.
- E4: frozen configuration, ≥5 independent final seeds where feasible.
- E5: endurance and recovery.

Separate tuning from final evaluation. Use independent evaluation environments and raw returns.

Report per-seed curves, mean, median, SD, uncertainty, paired differences, sample efficiency, throughput, failure rate, and resource cost.

Do not treat episodes as independent training seeds. Never cherry-pick runs.

Promote only after correctness gates and preregistered performance/noninferiority criteria pass. Report INCONCLUSIVE when evidence is insufficient.

## 10. Logs, Visualization, and Gotchas

Prefer TensorBoard, structured JSONL, Matplotlib, and static HTML; avoid unnecessary dashboard services.

Each run requires immutable provenance: run ID, source SHA, algorithm revision, environment/dependencies, config digest, seed, hardware, budgets, evaluation protocol.

Events require schema version, sequence, UTC/monotonic time, worker, versions, environment steps, committed updates, metrics, severity, and errors.

Capture returns, losses, entropy, KL, clipping, gradient norms, numerical failures, replay occupancy, queue depth, version lag, Redis latency/retries, checkpoints, throughput, lifecycle, CPU/RAM/GPU/disk.

Define units and aggregation semantics. Bound logs, rotate files, enforce retention and disk guards.

Generate reproducible reports containing learning curves, individual seeds, uncertainty bands, baseline comparisons, return distributions, optimization diagnostics, resource timelines, recovery events, and acceptance status.

Preserve raw CSV/JSONL and manifests. Never fabricate missing measurements.

GOTCHAS.md entries require stable ID, SHA, issue IDs, invariant, reproduction, root cause, rejected hypotheses, fix, regression test, applicability, and reusable principle.

Deduplicate by root cause. Search prior Gotchas before related work. Extract shared helpers only when tested reuse demonstrably reduces risk.

## 11. Acceptance and Git

Gate statuses: PASS, FAIL, BLOCKED, NOT_RUN, INCONCLUSIVE.

- A0 Provenance: verified evidence, source, environment.
- A1 Mathematics: independent Golden Tests; no unresolved mathematical P0.
- A2 Reliability: component, Redis, checkpoint, transaction, lifecycle tests.
- A3 E2E: actual training, committed updates, independent evaluation, clean shutdown.
- A4 Science: preregistered multi-seed MuJoCo comparisons.
- A5 GPU: actual device/dtype consistency, safe resource use, recovery.
- A6 Scale: supported multi-GPU configurations, throughput, efficiency, endurance.

Use staged endurance runs: 15 minutes, one hour, longer when justified.

No unexecuted gate may pass.

Before each focused commit: inspect full diff, run relevant tests, check diff whitespace, scan secrets/artifacts, persist intent, commit, reconcile.

Run full regression and independent review at milestones.

Exclude virtual environments, bulky logs, checkpoints, videos, replay data, caches, and state databases from Git. Preserve compact evidence and recovery tooling.

Push verified commits only to an authorized recovery branch. Never force-push or automatically merge main.

## 12. Persistence, Termination, and Handoff

Measure progress through verified invariants, closed issues, accepted commits, passed gates, and valid experiments—not repeated activity.

Use bounded command/experiment timeouts, worker heartbeats, lease ownership, and resource guards.

Continue across context compaction by rereading ledger, Git, Gotchas, and HANDOFF.md.

On interruption, stop admissions, preserve recoverable state, checkpoint or terminate owned processes, release leases, and record next actions.

Never claim automatic restart without an actual supervisor.

Stop only when actionable work is complete, remaining work is genuinely blocked, safety boundaries are reached, or further iterations lack justified information gain.

Maintain complete R2 recovery matrix, new findings, mathematical contracts, Golden Tests, fault tests, MuJoCo tooling, reports, Gotchas, independent commits, machine-readable acceptance, and restartable handoff.

At milestones report HEAD, issue statuses, exact executed tests, experiment seeds/budgets, GPU impact, fault outcomes, A0–A6, artifacts, commits, blockers, and next three actions.

Distinguish observed facts, proofs, executed tests, statistical findings, static risks, hypotheses, and unexecuted work.

EXECUTE NOW

Initialize evidence, current baseline, environment, and durable recovery state. Reproduce the highest-value actionable P0 defect.

Repair, test, independently verify, document, commit, reconcile, and repeat.

Use at most three subagents if available. Use GPU only when safely available.

Do not stop at planning. Compound verified engineering knowledge continuously.
