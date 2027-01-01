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