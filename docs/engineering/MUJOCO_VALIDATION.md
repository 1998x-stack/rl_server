# MuJoCo and Scientific Validation

## Environment (fresh baseline on this host)

Captured at `2027-01-01T15:19:03Z` in `.state/evidence/baseline/environment.json`:

- Python 3.10.12 (`/usr/bin/python3`)
- torch 2.10.0+cu128, NumPy 2.2.6, gymnasium 1.3.0, mujoco 3.10.0
- redis 5.3.1, fakeredis 2.37.0, pytest 9.1.1, PyYAML 6.0.2
- CUDA reports 8x A100-SXM4-80GB; shared host. GPU 0 held ~52.2 GiB of other
  users' memory at baseline and other GPUs were in use. **All recovery runs use
  CPU and `CUDA_VISIBLE_DEVICES=""` unless a cooperative lease proves capacity.**
- No SLURM/MIG/container-variable allocation boundary was present in env.
- Disk: 1.1 TiB free on `/workspace` (94% used). RAM: 1007 GiB total, ~390 GiB
  available. CPUs: 144.

## Dependency and import policy

- Use `rl_server/config/default.yaml` `training.device: cpu` and enforce CPU
  in recovery tests. `mujoco` and `gymnasium` imports are verified above.
- Do not modify system/shared CUDA/PyTorch installations.
- Video probing (`EGL`/`OSMesa`) is separate from training; not attempted in
  this phase, will be marked `NOT_RUN` unless actually executed.

## Stage plan and status

| Stage | Budget | Seeds | Status | Notes |
| --- | --- | --- | --- | --- |
| E0 | reset + 100 valid steps | 1 | NOT_RUN | per supported env: Swimmer, InvertedPendulum, Hopper, HalfCheetah, Ant |
| E1 | 1k–5k steps smoke | 1 | NOT_RUN | CPU only |
| E2 | 10k–50k diagnostics | 1–3 | NOT_RUN | preregister before running |
| E3 | learning budget | ≥3 dev seeds | NOT_RUN | separate tuning/eval |
| E4 | frozen config | ≥5 final seeds | NOT_RUN | raw returns, paired differences |
| E5 | endurance/recovery | 15min/1h+ | NOT_RUN | checkpoint + resume injection |

## Preregistration template

Before each run record in `.state/recovery.sqlite3` (`experiments`) and
`runs/<run-id>/manifest.json`: run id, source SHA, algorithm revision,
environment id/version, config digest, seed, hardware, step budget, update
ratio, evaluation protocol, metrics, failure criteria, promotion thresholds.
Historical behavior may only be compared under matched conditions and with
version qualification.

## Validation constraints

- Discover exact Gymnasium IDs; never mix v4/v5 results without qualification.
- Use separate environments for DQN and MicroRTS.
- Report per-seed curves, mean/median/SD/uncertainty, paired differences,
  sample efficiency, throughput, failure rate, resource cost.
- Episodes are not independent training seeds; never cherry-pick.
- Report INCONCLUSIVE when evidence is insufficient.
