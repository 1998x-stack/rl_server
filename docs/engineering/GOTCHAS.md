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
