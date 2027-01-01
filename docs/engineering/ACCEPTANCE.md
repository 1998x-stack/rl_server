# Acceptance Gates

Gate statuses are PASS / FAIL / BLOCKED / NOT_RUN / INCONCLUSIVE. **No gate may
be marked PASS without an executed command and recorded evidence.** This file
is updated as evidence lands; the authoritative gate table lives in
`.state/recovery.sqlite3` (`gates`) and is rendered into
`R2_RECOVERY_MATRIX.md`.

| Gate | Current | Evidence | Requirement |
| --- | --- | --- | --- |
| A0 Provenance | PASS | `.state/evidence/baseline/environment.json`, `.state/evidence/r2_archive/README.txt` | archive blob SHA `9121a070...` verified, HEAD/branch/worktree and fresh host baseline recorded |
| A1 Mathematics | FAIL | `.state/evidence/reproduction_r2.log` | independent golden tests, no unresolved mathematical P0 (currently R2-001/002/010/017/019/020 confirmed) |
| A2 Reliability | FAIL | `.state/evidence/reproduction_r2.log` | component/Redis/checkpoint/transaction/lifecycle tests (currently R2-003/004/007/011/012/016 confirmed) |
| A3 E2E | NOT_RUN | - | actual local CPU training, committed updates, independent evaluation, clean shutdown |
| A4 Science | NOT_RUN | - | preregistered multi-seed MuJoCo comparisons |
| A5 GPU | FAIL | `.state/evidence/reproduction_r2.log` | actual device/dtype consistency, safe resource use, recovery (R2-018 confirmed; CPU fallback enforced) |
| A6 Scale | NOT_RUN | - | supported multi-GPU configurations, throughput, efficiency, endurance |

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
