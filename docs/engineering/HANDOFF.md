# Recovery Handoff

## Current state (2027-01-01T15:20Z)

- Worktree: `/workspace/data/xieming/codes/rl_server-recovery`
- Branch: `recovery/r2-v2.1`
- HEAD: `b444a7c19291bbe2bbe4fa5ab37a585b87f50860` (baseline `649aade9...` + evidence zip upload)
- Authoritative ledger: `.state/recovery.sqlite3` (schema v1, WAL, FK on)
- Derived status: `.state/status.json`
- Locks: `.state/locks/ledger.lock` (flock single-writer)
- Evidence: `.state/evidence/` (archive extraction, baseline, reproduction)
- Runs: `runs/<run-id>/` (ignored artifacts; compact manifests tracked in ledger)
- Matrix: `docs/engineering/R2_RECOVERY_MATRIX.md` (49 issues reconciled)
- Gotchas: `docs/engineering/GOTCHAS.md`
- Contracts: `MATHEMATICAL_CONTRACTS.md`, `DISTRIBUTED_CONTRACTS.md`
- Acceptance: `ACCEPTANCE.md`; MuJoCo plan: `MUJOCO_VALIDATION.md`

## Baseline evidence

- Archive blob SHA verified: `9121a070f74d1d1d92860d091a06d5c0c9fd420d`.
- Fresh host: Python 3.10.12, torch 2.10.0+cu128, gymnasium 1.3.0, mujoco
  3.10.0, numpy 2.2.6, pytest 9.1.1, redis 5.3.1, fakeredis 2.37.0.
- `pytest tests -q`: 239 passed (12.69s).
- `compileall`: rc 0.
- Independent R2 reproduction: 23/23 observed findings reproduced (21 unique
  defects + golden lock R2-006 verified correct).

## Environment safety

- Shared 8x A100 host; GPU 0 held ~52.2 GiB other-user memory. Recovery runs
  force CPU (`training.device: cpu`, `CUDA_VISIBLE_DEVICES=""` in probes).
- Never kill unrelated processes or reset GPUs; GPU admission requires a
  cooperative lease and preallocation recheck. No GPU gate has passed.

## Restart procedure

1. Re-read `docs/engineering/PROMPT_V2.1.md`, `AGENTS.md`, `CLAUDE.md`.
2. Read this handoff and `docs/engineering/R2_RECOVERY_MATRIX.md`.
3. Inspect `git status`, `git log -3`, and query `.state/recovery.sqlite3`
   (issues, commit_intents, leases, gates). Adopt/reconcile any committed SHA;
   quarantine divergent state.
4. Re-run baseline if host/environment may have changed; never reuse
   historical evidence as current evidence.
5. Resume snowball loop at highest priority open P0.

## Next actions

1. Fix P0 mathematics batch: DQN dueling centering (R2-001), SAC soft target
   entropy (R2-002), PPO final-transition GAE + joint ratio (R2-010/020),
   MaskedCategorical entropy (R2-017), device safety (R2-018).
2. Fix atomic updates: aggregator publish-after-failure (R2-003), gradient
   overflow (R2-004), assembler partial mutation (R2-007), checkpoint partial
   load (R2-016), train loop version advance (R2-029).
3. Continue through trajectories, distributed reliability, TD3 rewrite, GPU
   correctness, then CPU MuJoCo E0–E3 validation and A3 E2E.
