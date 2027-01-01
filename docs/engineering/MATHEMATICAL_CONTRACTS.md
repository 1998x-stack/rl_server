# Mathematical Contracts

Ground truth: commit `649aade916af31ce043f8ca787dc1d1471ced12a` (R2 baseline),
current recovery branch `recovery/r2-v2.1`. All tolerances below are dtype-aware:
float32 absolute tolerance `1e-5` unless a tighter analytic bound is stated.

## 0. Shared trajectory and gradient contracts

- **Transition fields**: observation, action, reward, next observation,
  `terminated`, `truncated`, env/lane id, episode/sequence id, behavior policy
  version, behavior log-probability. `terminated=True` stops bootstrap;
  `truncated=True` bootstraps from the true final observation and severs GAE
  propagation into the next episode.
- **Lane independence**: a sample batch from lane `i` may not change targets,
  advantages or gradients of lane `j` except through explicit aggregation.
- **Batch invariance**: unrelated rows in a batch cannot change a row's output
  (Dueling per-state centering, layer-norm-equivalent operations, exploration).
- **Version provenance**: `behavior_version` (sampling), `grads_version`
  (gradient computation), `committed_version` (applied/published model) are
  distinct and must be transported explicitly; envelope relabeling is illegal.
- **Gradient contract**: sequence length == trainable parameter count, exact
  shape match, floating dtype compatible with parameter dtype (cast to the
  parameter's dtype, never blindly float32), all elements finite, version is
  `int` and within lag window, and the accumulated sum must remain finite.

## 1. DQN Classic (`DQNGymClassic`)

- Architecture: shared MLP trunk; Dueling heads
  `Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)` where the mean is over the action
  axis per sample (`dim=-1, keepdim=True`).
- Target: Double DQN:
  `a* = argmax_a Q_online(s',a)`,
  `y = r + gamma * (1 - terminated) * Q_target(s', a*)`.
- Replay: stores explicit `(s, a, r, done_or_truncated, s')` plus boundary
  flags; target uses `terminated` only; truncation keeps bootstrap from the
  true final observation and resets the episode.
- Exploration: epsilon-greedy independently per environment/step.
- Optimizer: cached Adam per model; gradients assigned with parameter dtype.
- Status: **R2-001 fixed (batch centering)**; R2-022/023/024/025 open/being
  repaired.

## 2. DQN Atari (`DQNAtari`)

- Nature CNN trunk + Dueling heads (per-state centering already correct in
  baseline), frame-stacked 84x84x4 input.
- Same Double DQN target and replay boundary contract as Classic; rewards are
  clipped to `[-1, 1]`; Huber loss; global grad-norm clipping with pre-clip
  metric telemetry.
- Status: shares R2-022/023/024/025 with DQN Classic (open).

## 3. PPO Normal (`MujocoNormal`)

- Diagonal Gaussian policy with bounded mean (`tanh`), learnable `log_std`;
  value head `V(s)`.
- **Joint-action ratio** for a multi-dimensional continuous action:
  `rho_t = exp(sum_d log pi_new(a_{t,d}|s_t) - sum_d log pi_old(a_{t,d}|s_t))`.
  The historical `mixed`/per-dimension variants are nonstandard ablations and
  must not be the silent default.
- Clipped surrogate: `L^CLIP = -E[min(rho A, clip(rho,1-e,1+e) A)]` for both
  advantage signs.
- GAE covers **all T transitions**:
  `delta_t = r_t + gamma * (1 - terminated_t) * V(s_{t+1}) - V(s_t)`,
  `A_t = delta_t + gamma * lambda * (1 - terminated_t) * (1 - truncated_t) * A_{t+1}`.
  Returns `R_t = A_t + V(s_t)`; the last transition is not dropped.
- Status: R2-010/020 open/being repaired; truncation R2-021 open.

## 4. PPO Beta (`MujocoBeta`)

- Beta distribution policy on `[0,1]` mapped to `[-MAX_ACTION, MAX_ACTION]`;
  log-prob is evaluated on the sampled `[0,1]` action (before linear mapping).
- Same joint ratio, clipping, GAE-all-transitions and boundary contracts as
  PPO Normal. Entropy is the Beta differential entropy, not comparable across
  algorithms without qualification.
- Status: same as PPO Normal (R2-010/020/021 open/being repaired).

## 5. PPO MicroRTS (`MicroRTS`)

- Eight masked categorical action lanes (100, 6, 4, 4, 4, 4, 7, 49). Legality
  masks apply `-inf` logits; all-masked rows fall back to raw finite logits and
  the reported entropy must match that exact distribution without NaN
  gradients.
- Joint ratio across lanes, clipped PPO loss, value MSE, entropy bonus.
- GAE covers all T transitions and preserves terminated/truncated boundaries;
  lane independence is required (one lane's episode end cannot leak advantage
  into another lane).
- Status: R2-017 entropy fixed; R2-026/027 open.

## 6. SAC (`SACMujocoNormal`)

- Twin online critics `Q1,Q2` plus target critics `Q1',Q2'` (Polyak `tau`),
  squashed Gaussian policy `a = tanh(mu + sigma*xi)` with tanh Jacobian
  log-prob correction.
- Soft Bellman target:
  `y = r + gamma*(1-terminated)*[min(Q1'(s',a'),Q2'(s',a')) - alpha*log pi(a'|s')]`.
- Actor objective: `E[alpha*log pi(a|s) - min(Q1(s,a),Q2(s,a))]` with critic
  parameters frozen during actor backward.
- Temperature `log_alpha` optimized toward target entropy `-act_dim`; separate
  cached optimizers for policy, critics and alpha; target critics are not in
  the gradient aggregation parameter list.
- Status: R2-002 (missing entropy in target) and R2-028 (tanh log-prob API)
  open/being repaired.

## 7. TD3 (`TD3MujocoNormal`)

- Deterministic actor `mu(s)` plus twin critics `Q1,Q2` and target critics
  `Q1',Q2'`, target actor `mu'`.
- Target policy smoothing: `a' = clip(mu'(s') + clip(noise,-c,c), -A, A)`.
- Clipped double-Q target: `y = r + gamma*(1-terminated)*min(Q1'(s',a'), Q2'(s',a'))`.
- Delayed actor updates (`policy_delay`), Polyak sync of targets, replay
  semantics with explicit next observation and boundary flags.
- Revision: `td3-v2` (rewritten from the historical PPO/Q hybrid; old
  TD3 checkpoints are structurally incompatible and require explicit migration).
- Status: R2-019 fixed and golden-tested (structure, smoothing clip, clipped
  min-Q target, delayed actor, exact Polyak blend).

## Golden-test requirements

Each algorithm repair must ship independent golden tests using hand-computed
tensors or NumPy references, covering batch permutation/invariance, unrelated
sample invariance, lane isolation, gradient ownership, probability
conservation, extreme values, NaN/Inf, empty/singleton batches and boundary
conditions. Tests must be demonstrated to fail on the defective baseline and
pass after the fix.
