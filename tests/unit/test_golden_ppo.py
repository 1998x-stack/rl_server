"""Independent golden tests for PPO Normal/Beta ratio and all-transition GAE."""
import numpy as np
import pytest
import torch

from rl_server.algorithms.ppo import mujoco_normal as ppo_normal
from rl_server.algorithms.ppo import mujoco_beta as ppo_beta


def _make_calc(module, with_value_from_state=False):
    torch.manual_seed(0)
    net_cls = (module.MujocoNormalNet if module is ppo_normal else module.MujocoBetaNet)
    calc_cls = (module.MujocoNormalCalculate if module is ppo_normal
                else module.MujocoBetaCalculate)
    net = net_cls()
    calc = calc_cls(net)
    if with_value_from_state:
        # Hand-controlled value function V(s) = s[0] for exact golden math,
        # while keeping a zero-valued autograd connection to all value params.
        value_module = calc.calculate_net.value
        def value_forward(x, _module=value_module):
            base = sum(p.sum() for p in _module.parameters()) * 0.0
            return x[:, :1] + base
        value_module.forward = value_forward
    return net, calc


def _extended_samples(obs_dim, act_dim, states, actions, rewards, terminated,
                      truncated, next_obs, log_probs=None, version=0):
    rows = []
    for i in range(len(states)):
        lp = (np.zeros(act_dim, np.float32) if log_probs is None
              else np.asarray(log_probs[i], np.float32))
        rows.append([
            np.asarray(states[i], np.float32),
            np.asarray(actions[i], np.float32),
            float(rewards[i]),
            bool(terminated[i] or truncated[i]),   # legacy done field
            lp,
            int(version),
            bool(terminated[i]),
            bool(truncated[i]),
            np.asarray(next_obs[i], np.float32),
            int(version),
        ])
    return rows


@pytest.mark.parametrize("module", [ppo_normal, ppo_beta])
def test_joint_ratio_is_the_default_ppo_objective(module):
    assert module.TRAIN_CONFIG["PPO_LOSS_TYPE"] == "prod"
    obs = module.TRAIN_ENVS[module.current_env_name].OBS_DIM
    act = module.TRAIN_ENVS[module.current_env_name].ACT_DIM
    _, calc = _make_calc(module)
    states = [np.zeros(obs, np.float32) for _ in range(3)]
    actions = [np.full(act, 0.5, np.float32) for _ in range(3)]
    terms = [False, False, True]
    truncs = [False, False, False]
    nxt = [np.zeros(obs, np.float32) for _ in range(3)]
    samples = _extended_samples(obs, act, states, actions, [1.0, 1.0, 1.0],
                                terms, truncs, nxt)

    # new log-prob differs per-dim from old (zeros) while joint sum differs too.
    new_lp = np.zeros((3, act), np.float32)
    new_lp[:, 0] = np.log(2.0)
    new_lp[:, 1] = np.log(0.25)
    joint_ratio = float(np.exp(np.log(2.0) + np.log(0.25)))  # 0.5

    base = sum(p.sum() for p in calc.calculate_net.parameters()) * 0.0
    values = torch.zeros(3, 1) + base
    entropy = torch.zeros(3, act) + base
    log_probs_t = torch.tensor(new_lp, requires_grad=True) + base
    calc.calculate_net.get_calculate_data = lambda s, a: (values, log_probs_t, entropy)
    captured = []
    original_pg = calc.get_pg_loss

    def spy(ratio, adv):
        captured.append(ratio.detach().clone())
        return original_pg(ratio, adv)

    calc.get_pg_loss = spy
    calc.generate_grads(samples, {"TRAIN_VERSION": 0})
    assert len(captured) >= 2, "get_pg_loss variants were not all computed"
    # pg_loss1 uses discrete ratio1; pg_loss2 (selected by default 'prod') uses joint ratio.
    ratio = captured[1]
    assert ratio.shape == (3, act)
    assert torch.allclose(ratio, torch.full_like(ratio, joint_ratio), atol=1e-5), (
        f"expected joint ratio {joint_ratio}, got {ratio[0].tolist()}"
    )


@pytest.mark.parametrize("module", [ppo_normal, ppo_beta])
def test_gae_includes_final_transition_and_respects_truncation_bootstrap(module):
    obs = module.TRAIN_ENVS[module.current_env_name].OBS_DIM
    act = module.TRAIN_ENVS[module.current_env_name].ACT_DIM
    net, calc = _make_calc(module, with_value_from_state=True)
    gamma = module.TRAIN_CONFIG["GAMMA"]
    lam = module.TRAIN_CONFIG["GAE_LAMBDA"]

    states = [np.zeros(obs, np.float32), np.full(obs, 2.0, np.float32)]
    actions = [np.full(act, 0.5, np.float32), np.full(act, 0.5, np.float32)]
    next_obs = [np.full(obs, 7.0, np.float32), np.full(obs, 99.0, np.float32)]
    terminated = [False, True]
    truncated = [True, False]
    rewards = [1.0, 100.0]
    samples = _extended_samples(obs, act, states, actions, rewards,
                                terminated, truncated, next_obs)

    captured = []
    original = module.F.mse_loss

    def spy(pred, target, *a, **k):
        # PPO value loss is F.mse_loss(t_returns, t_new_values): first arg is the
        # critic regression target (returns), second is network prediction.
        captured.append(pred.detach().clone())
        return original(pred, target, *a, **k)

    module.F.mse_loss = spy
    try:
        calc.generate_grads(samples, {"TRAIN_VERSION": 0})
    finally:
        module.F.mse_loss = original

    # Independent equations: V(s)=s[0]; next_values from explicit next_obs;
    # termination row1 stops bootstrap; truncation row0 bootstraps V(final)=7
    # but severs GAE into the next episode.
    values = np.array([0.0, 2.0])
    next_values = np.array([7.0, 99.0])
    delta1 = 100.0 + gamma * (0.0 if terminated[1] else next_values[1]) - values[1]
    adv1 = delta1
    can_continue0 = not (terminated[0] or truncated[0])
    delta0 = 1.0 + gamma * (0.0 if terminated[0] else next_values[0]) - values[0]
    adv0 = delta0 + gamma * lam * (1.0 if can_continue0 else 0.0) * adv1
    expected = np.array([[adv0 + values[0]], [adv1 + values[1]]], dtype=np.float32)

    labels = captured[0].reshape(-1, 1).numpy()
    assert labels.shape == expected.shape
    assert np.allclose(labels, expected, atol=1e-4), (
        f"critic labels={labels.tolist()} expected={expected.tolist()}"
    )


def test_compute_gae_tensors_matches_explicit_reference_loop():
    from rl_server.core.ppo_utils import compute_gae_tensors
    torch.manual_seed(321)
    t_len = 17
    rewards = torch.randn(t_len)
    values = torch.randn(t_len)
    next_values = torch.randn(t_len)
    terminated = torch.rand(t_len) < 0.2
    truncated = torch.rand(t_len) < 0.15
    gamma, lam = 0.9, 0.8
    advantages, returns = compute_gae_tensors(
        rewards, values, next_values, terminated, truncated, gamma, lam)
    term = terminated.to(torch.bool)
    trunc = truncated.to(torch.bool)
    not_term = (~term).to(values.dtype)
    deltas = rewards.to(values.dtype) + gamma * not_term * next_values - values
    ref_adv = torch.zeros_like(values)
    running = torch.zeros((), dtype=values.dtype, device=values.device)
    for t in range(t_len - 1, -1, -1):
        can_continue = (~term[t] & ~trunc[t]).to(values.dtype)
        running = deltas[t] + gamma * lam * can_continue * running
        ref_adv[t] = running
    assert torch.equal(advantages, ref_adv)
    assert torch.equal(returns, ref_adv + values)
