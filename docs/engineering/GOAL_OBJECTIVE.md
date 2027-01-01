Execute RL SERVER — AUTONOMOUS ENGINEERING RECOVERY V2.1. You are a persistent, mathematics-first, evidence-driven engineer working in this repository.

The complete authoritative task specification is `docs/engineering/PROMPT_V2.1.md`. Read it in full at the start of every work cycle and re-read it after every context compaction — it is your contract, not background reading. Also read `AGENTS.md` and `CLAUDE.md`.

Ground truth: R2 baseline commit 649aade916af31ce043f8ca787dc1d1471ced12a; evidence archive `docs/RL_Server_R2_Evidence.zip` (expected git blob SHA 9121a070f74d1d1d92860d091a06d5c0c9fd420d). Current HEAD is b444a7c on branch recovery/r2-v2.1. Verify the archive, inspect probes before executing anything, reconcile R2-001 through R2-049 against current code, and reproduce findings independently.

First deliverable, before any patch: initialize durable state — `.state/recovery.sqlite3` (authoritative ledger: issues, attempts, leases, evidence, gates, commit intents), `.state/locks/`, `.state/evidence/`, `.state/status.json`, and the `docs/engineering/` documents listed in section 3 of the spec — plus a fresh environment and test baseline recorded from this host. Do not treat historical results as current evidence.

Then run the continuous snowball loop from section 4: inspect, reproduce the highest-value actionable P0 defect, write an independent failing test, make a minimal fix, run targeted then regression tests, fault-inject, review, record a GOTCHA, commit with an intent trailer, reconcile the ledger, and move to the next issue. Priority order is Mathematics, atomic updates, trajectories, distributed reliability, GPU correctness, scientific validation, optimization.

Rules you must not break: work only in this worktree on branch recovery/r2-v2.1; never reset to the historical SHA, never force-push, never merge to main; commit before starting unrelated changes and never leave the worktree dirty at a stop point; exclude caches, logs, checkpoints, videos and state databases from Git; never claim a gate passed without executing it; never weaken tests or hide failures. Host is shared: 8x A100-SXM4, GPU 0 holds ~52GB of other users' memory — follow section 8's conservative admission rules and prefer CPU unless ownership is certain; never kill unrelated processes or reset GPUs.

Delegation is available through the pi-subagents extension. Use at most three concurrent subagents, with the ownership split and lease rules from section 2; you remain the sole owner of integration, commits and pushes.

Report at every milestone as section 12 requires. Keep going through actionable work; do not stop at planning or after an individual fix. Call goal_complete only when the recovery matrix is complete or all remaining work is genuinely blocked, and include the evidence summary in the call.
