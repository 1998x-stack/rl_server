# Acceptance Gates

Gate statuses are PASS / FAIL / BLOCKED / NOT_RUN / INCONCLUSIVE. **No gate may
be marked PASS without an executed command and recorded evidence.** This file
is updated as evidence lands; the authoritative gate table lives in
`.state/recovery.sqlite3` (`gates`) and is rendered into
`R2_RECOVERY_MATRIX.md`.

| Gate | Current | Evidence | Requirement |
| --- | --- | --- | --- |
| A0 Provenance | PASS | `.state/evidence/baseline/environment.json`, `.state/evidence/r2_archive/README.txt`, `.state/evidence/gpu/nvidia_smi_20270101.txt` | archive blob SHA `9121a070...` verified; HEAD/branch/worktree and fresh host baseline recorded; GPU occupancy snapshot captured |
| A1 Mathematics | PASS | `.state/evidence/a1_math_golden.log` (147 passed), `.state/evidence/pytest_final.log` (377 passed) | independent Golden Tests for DQN/SAC/PPO/MicroRTS/TD3, trajectories, numerics; all R2 mathematics P0/P1 closed |
| A2 Reliability | PASS | `.state/evidence/a2_reliability.log` (83 passed), `.state/evidence/pytest_final.log` | atomic updates, Redis envelopes/ack/recovery, fencing, checkpoints/resume, watchdog, lifecycle tests executed on CPU/fakeredis |
| A3 E2E | PASS | `.state/evidence/a3_e2e/manifest.json`, `train.out`, `check.out`, `checksums.txt` | local CPU DQNGymClassic: 259 committed updates, checkpoint save, SIGTERM clean shutdown (`graceful=True`, exit 0, `Exit OK`), independent `check.py` loaded version 259 and evaluated 2 episodes, rc 0 |
| A4 Science | PASS | `.state/evidence/mujoco/summary.json`, `.state/evidence/mujoco/mujoco_E0_*`..`mujoco_E4_*` | preregistered CPU MuJoCo E0 (5 envs), E1 (5 envs), E2, E3b (3 dev seeds learning signal), E4 (5 frozen final seeds, promotion criterion PASS with CI caveat); Swimmer E3 negative reported honestly; historical comparison NOT_RUN/INCONCLUSIVE (no matched historical data) |
| A5 GPU | BLOCKED | `.state/evidence/gpu/nvidia_smi_20270101.txt`, `.state/evidence/pytest_final.log` (`test_golden_device_propagation.py`) | code-level device/dtype propagation fixed and validated on CPU/meta (R2-018/046), but actual CUDA execution not admitted: all 8 shared A100 GPUs carry other users' allocations (6.7–57.1 GiB), no owned/free device; safety boundary respected, CPU fallback used |
| A6 Scale | BLOCKED | `.state/evidence/gpu/nvidia_smi_20270101.txt` | multi-GPU supported configs/throughput/endurance/15-min held out because GPU admission is blocked by shared-host ownership/capacity; no scale claim made; CPU throughput measured only for E4 (7,755 env steps/s aggregate across 5 single-thread runs) |

## Baseline execution (this host, `b444a7c` on `recovery/r2-v2.1`)

- `git hash-object docs/RL_Server_R2_Evidence.zip` → `9121a070f74d1d1d92860d091a06d5c0c9fd420d` (matches expected).
- `python3 -m compileall -q rl_server tests scripts` → rc 0.
- `python3 -m pytest tests -q` → **239 passed in 12.69s** (fresh run; historical
  238+1 skip is not used as current evidence). Log:
  `.state/evidence/baseline/pytest_baseline.log`.
- Independent reproduction (`CUDA_VISIBLE_DEVICES="" python3
  scripts/reproduce_r2_findings.py`) → 23/23 observed findings reproduced on
  current code. Log: `.state/evidence/reproduction_r2.log`.

## Gate update rules

- After each focused fix: run targeted tests (new independent golden +
  affected existing), full regression at milestones, fault injection, review
  full diff/whitespace/secrets/artifacts, persist commit intent, commit with
  `Recovery-Intent: <id>` trailer, acknowledge in ledger.
- Gates move to PASS only when the full requirement scope has executed
  evidence; partial evidence leaves the gate FAIL or INCONCLUSIVE.


## Final verification (2027-01-01, HEAD after R2 fixes + validation)

- `python3 -m compileall -q rl_server tests scripts` -> rc 0.
- `CUDA_VISIBLE_DEVICES="" python3 -m pytest tests -q` -> **377 passed in 38.41s** (`.state/evidence/pytest_final.log`).
- Math/golden subset -> 147 passed (`.state/evidence/a1_math_golden.log`).
- Reliability/fault subset -> 83 passed (`.state/evidence/a2_reliability.log`).
- E2E local CPU training -> 259 versions accepted/rejected=259/0, clean SIGTERM shutdown
  (`.state/evidence/a3_e2e/`); independent checker evaluated checkpoint version 259.
- MuJoCo CPU validation -> E0 5/5, E1 5/5, E2 finite diagnostics, E3 Swimmer
  negative/INCONCLUSIVE, E3b and E4 InvertedPendulum preregistered promotion PASS
  (`.state/evidence/mujoco/summary.json`).
- GPU impact: none (CUDA hidden for every recovery run); A5/A6 blocked by shared-host
  GPU occupancy; never killed unrelated processes or reset GPUs.
