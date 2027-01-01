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

## Preregistration (2027-01-01T16:45Z, base algorithm SHA `fecd098`)

Registered before executing E1–E3 training runs. All runs are CPU-only
(`CUDA_VISIBLE_DEVICES=""`, `training.device=cpu`) because live `nvidia-smi`
showed every GPU occupied by other users (GPU0 52.2 GiB, min 6.7 GiB, no free
device; shared-host admission rule forbids uncertain ownership).

### Shared protocol

- Harness: `scripts/mujoco_validation.py`; immutable provenance (`source_sha`,
  command, env, hardware, timestamp, result sha256) in `runs/mujoco/<run-id>/manifest.json`.
- Pinned dependencies (verified on this host): gymnasium 1.3.0, mujoco 3.10.0,
  torch 2.10.0+cu128 (CPU execution), numpy 2.2.6.
- Exact environment IDs: `Swimmer-v4`, `InvertedPendulum-v4`, `Hopper-v4`,
  `HalfCheetah-v4`, `Ant-v4` (Gymnasium emits deprecation notices for v4 vs
  v5; v4 IDs are kept explicit and results are not mixed with v5).
- Determinism: seeds set via `setup_seed(derive_worker_seed("mujoco_train", seed, run_seed=seed))`,
  one torch CPU thread; environment seeds `seed*1000+i`; evaluation envs are
  separate objects with independent seeds and never used for training.
- Evaluation protocol: deterministic policy output clipped to the environment
  action bounds; 5 independent episodes per evaluation with seeds `9001..9005`,
  max 1000 steps each; raw undiscounted returns reported per evaluation seed,
  plus mean/median/SD/SE and paired differences. Random baseline uses
  `RandomState(seed+17)` uniform actions on the same evaluation seeds.
- Failure criteria: any non-finite observation/reward/action/gradient/parameter,
  any crash, or an update not succeeding -> FAIL. No skipping or tolerance inflation.

### Stages and budgets

| Stage | Scope | Config | Budget | Promotion / pass criterion |
| --- | --- | --- | --- | --- |
| E0 | 5 envs (`RL_MUJOCO_ENV` each), seed 0 | random uniform actions | reset + 100 valid steps each | 100 finite steps, shapes/bounds match, no crash |
| E1 | 5 envs, seed 0 | untrained PPO Normal inference (single env, autoreset) | 2000 steps each | 2000 valid finite steps, autoreset honored, throughput recorded |
| E2 | `Swimmer-v4`, seed 0 | PPO Normal, 8 envs x 250 steps/update, defaults (`lr=2.5e-4`, `gamma=0.99`, `lambda=0.95`, `clip=0.2`, `ent=0.2`, `vf=4`, `PPO_LOSS_TYPE=prod`, hidden 32) | 10,000 env steps (5 updates) | diagnostics only: finite grads/updates, evaluation completes; no promotion claim |
| E3 | `Swimmer-v4`, seeds 101/202/303 | same PPO Normal config; 8 envs x 250 steps/update | 60,000 env steps/seed (30 updates), 5 eval episodes/seed | Learning signal: all finite; mean post return > mean random + 10.0 AND mean paired post-pre > 10.0 AND >=2/3 seeds improve mean return over pre; otherwise learning claim is INCONCLUSIVE (results still reported) |
| E4 | Frozen config, >=5 seeds | not registered yet (separate preregistration required) | not run | only after E3 passes |
| E5 | Endurance/recovery | not registered yet | 15 min/1h+ staged | only after correctness gates |

- Historical noninferiority: no matched historical MuJoCo run exists in the R2
  evidence archive; therefore historical comparison is reported NOT_RUN /
  INCONCLUSIVE and no superiority claim over historical results is made.
- Tuning/final separation: E2 is diagnostic only; E3 thresholds above are fixed
  before E3 execution and will not be tuned after observing E3 outcomes.

## E3 Swimmer result (executed 2027-01-01T16:47Z, source HEAD `0490c38` + tooling)

Preregistered E3 completed for seeds 101/202/303, 30 updates / 60,000 env
steps each, all finite and clean (`runs/mujoco/mujoco_E3_Swimmer_seed*/result.json`).
Per-seed evaluation means (5 independent eval episodes each):

| Seed | Pre | Post | Random | Post - Pre | Post - Random |
| --- | --- | --- | --- | --- | --- |
| 101 | -18.65 | -17.46 | 2.74 | +1.20 | -20.19 |
| 202 | -15.93 | -30.00 | 2.74 | -14.07 | -32.74 |
| 303 | +14.18 | +6.25 | 2.74 | -7.93 | +3.51 |

Threshold (mean post > mean random + 10, mean paired post-pre > 10, >=2/3 seeds
improve) **FAILED**: learning claim for PPO Normal defaults at 60k Swimmer
steps is **INCONCLUSIVE/negative**. No config was tuned after seeing these
results. E2 diagnostic (10k) also showed post-pre -19.68 mean.

## Preregistration E3b (2027-01-01T16:52Z, base source HEAD `0490c38`)

Separately preregistered before execution, motivated by the E3 negative result
and the supported-environment requirement (not by tuning E3 thresholds):

- Environment: `InvertedPendulum-v4` (exact ID; Gymnasium 1.3.0 / MuJoCo 3.10.0,
  CPU only), `RL_MUJOCO_ENV=InvertedPendulum`.
- Algorithm/config: PPO Normal (`ppo_normal`), defaults unchanged
  (`lr=2.5e-4`, `gamma=0.99`, `lambda=0.95`, `clip=0.2`, `max_clip=2`,
  `ent_coef=0.2`, `value_coef=4`, `PPO_LOSS_TYPE=prod`, hidden 64);
  8 envs x 250 steps/update.
- Seeds: dev seeds 101/202/303; 60,000 env steps/seed (30 updates).
- Evaluation: 5 independent episodes/seed, seeds 9001..9005, max 1000 steps,
  deterministic clipped action; random baseline same protocol.
- Promotion criterion (same as E3): all finite; mean post > mean random + 10.0
  AND mean paired post-pre > 10.0 AND >=2/3 seeds improve; otherwise
  INCONCLUSIVE, no promotion.
- Historical comparison: still NOT_RUN/INCONCLUSIVE (no matched historical run
  in archive). E4 requires a separate preregistration and >=5 final seeds.

## E3b InvertedPendulum result (executed 2027-01-01T16:53Z)

All 3 dev seeds completed 30 updates / 60,000 steps with finite checks passing
(`runs/mujoco/mujoco_E3b_InvertedPendulum_seed*/result.json`):

| Dev seed | Pre | Post | Random | Post-Pre | Post-Random |
| --- | --- | --- | --- | --- | --- |
| 101 | 15.8 | 41.2 | 6.0 | +25.4 | +35.2 |
| 202 | 15.6 | 26.8 | 6.0 | +11.2 | +20.8 |
| 303 | 8.0 | 13.6 | 6.0 | +5.6 | +7.6 |
| mean | 13.13 | 27.20 | 6.00 | +14.07 | +21.20 |

Post mean 27.2 > random 6.0 + 10.0; mean paired post-pre +14.07 > 10.0; 3/3
seeds improved -> **PASS preregistered E3b learning criterion** (no tuning).

## Preregistration E4 (2027-01-01T16:55Z, frozen configuration)

Preregistered before execution with 5 new independent final seeds; config
frozen exactly from E3b: `InvertedPendulum-v4`, PPO Normal defaults, 8 envs x
250 steps/update (2000/env step per update), 60,000 env steps (30 updates),
CPU-only, one torch thread. Final training seeds: **401, 502, 603, 704, 805**.
Independent final evaluation protocol: 5 episodes per seed with new evaluation
seeds `19001..19005`, max 1000 steps, deterministic mu clipped to action bounds;
random baseline same protocol; pre-training evaluation on the same final eval
seeds.

Reported statistics: per-seed raw returns and paired differences, mean, median,
SD, SE, 95% t confidence interval, aggregate sample efficiency (steps/sec) and
failure count. Promotion/noninferiority criteria fixed now: all runs finite/no
crash; mean post > mean random + 10.0; mean paired post-pre > 10.0; >=4/5 seeds
improve over their pre-policy. No cherry-picking; all five seeds included.

## E4 frozen final result (executed 2027-01-01T16:57Z)

All 5 final seeds (401/502/603/704/805) completed 30 updates / 60,000 env
steps with finite checks passing (`runs/mujoco/mujoco_E4_InvertedPendulum_seed*/result.json`,
summary in `.state/evidence/mujoco/summary.json`). New independent eval seeds
19001..19005:

| Final seed | Pre | Post | Random | Post-Pre | Post-Random |
| --- | --- | --- | --- | --- | --- |
| 401 | 28.2 | 33.6 | 5.8 | +5.4 | +27.8 |
| 502 | 7.4 | 13.0 | 5.8 | +5.6 | +7.2 |
| 603 | 7.0 | 8.6 | 5.8 | +1.6 | +2.8 |
| 704 | 20.0 | 49.0 | 5.8 | +29.0 | +43.2 |
| 805 | 9.0 | 18.0 | 5.8 | +9.0 | +12.2 |

Aggregate: post mean **24.44** (median 18.0, SD 16.66), pre mean **14.32**,
random mean **5.80**; paired post-pre mean **+10.12** (SD 10.87, SE 4.86,
95% t CI **[-3.38, +23.62]**); 5/5 seeds improved; aggregate throughput
**7,755 env steps/s** across 5 concurrent single-thread CPU runs (each run
~7.5–7.9 s, 60k steps). Fails/no failures: 0 failures; all finite.
Preregistered promotion/noninferiority criterion **PASSED** (mean post 24.44 >
5.80+10 = 15.80; paired post-pre +10.12 > 10; 5/5 improve), with the caveat
that the 95% CI for the paired difference crosses zero (modest sample size,
high seed variance), so the learning signal is **supported but not strong**.
No cherry-picking: all five seeds are reported.

### Stage status summary

| Stage | Status | Evidence |
| --- | --- | --- |
| E0 | PASS (5/5 envs: 100 finite steps, exact v4 IDs) | `.state/evidence/mujoco/mujoco_E0_*` |
| E1 | PASS (5/5 envs: 2000 valid finite steps, autorereset) | `.state/evidence/mujoco/mujoco_E1_*` |
| E2 | PASS diagnostics (10k Swimmer, finite; post-pre -19.68) | `.state/evidence/mujoco/mujoco_E2_Swimmer_seed0` |
| E3 | INCONCLUSIVE/negative on Swimmer (copy: `mujoco_E3_Swimmer_*`) | `.state/evidence/mujoco/mujoco_E3_Swimmer_*` |
| E3b | PASS learning signal (InvertedPendulum 3 dev seeds; mean post 27.2 vs random 6.0, paired +14.07) | `.state/evidence/mujoco/mujoco_E3b_*` |
| E4 | PASS frozen 5-seed promotion criterion (mean post 24.44, 5/5 improved, CI caveat) | `.state/evidence/mujoco/mujoco_E4_*`, `summary.json` |
| E5 | NOT_RUN (no 15-min endurance run executed; A6 blocked by shared-GPU safety boundary) | - |

Historical noninferiority remains NOT_RUN/INCONCLUSIVE: the R2 evidence archive
contains no matched historical MuJoCo baseline; no claim of superiority over
historical behavior is made. GPU was not touched: live `nvidia-smi` snapshot
`.state/evidence/gpu/nvidia_smi_20270101.txt` shows all 8 GPUs with other
users' allocations (6.7–57.1 GiB) and no free/owned device.
