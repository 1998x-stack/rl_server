"""Independent golden tests for SAC soft Bellman target and squashed log-prob."""
import numpy as np
import torch

from rl_server.algorithms.sac import mujoco_normal as sac


def _zero_policy_and_constant_targets(net, value=3.0):
    """Set policy to deterministic Normal(0, 1) and target critics to constant `value`."""
    with torch.no_grad():
        for module in (net.mu, net.log_std):
            for p in module.parameters():
                p.zero_()
        for group in (net.target_q1_value, net.target_q2_value):
            for p in group.parameters():
                p.zero_()
            list(group.parameters())[-1].fill_(value)


def _capture_targets(calc, data, net):
    captured = []
    original = sac.F.mse_loss

    def spy(pred, target, *args, **kwargs):
        captured.append(target.detach().clone())
        return original(pred, target, *args, **kwargs)

    sac.F.mse_loss = spy
    try:
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    finally:
        sac.F.mse_loss = original
    return captured


def _samples(n, obs_dim, act_dim, reward=1.0, done=False):
    return [[np.zeros(obs_dim, np.float32), np.zeros(act_dim, np.float32),
             reward, done, 0] for _ in range(n)]


def test_soft_bellman_target_includes_alpha_log_prob():
    torch.manual_seed(0)
    net = sac.MujocoNormalQNet()
    _zero_policy_and_constant_targets(net, value=3.0)
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    batch = sac.TRAIN_CONFIG["BATCH_SIZE"] + 2
    data = _samples(batch, obs, act, reward=1.0, done=False)

    target_net = calc.calculate_net
    if hasattr(target_net, "get_sample_with_log_prob"):
        target_net.get_sample_with_log_prob = lambda states: (
            torch.zeros(states.shape[0], act, device=states.device),
            torch.full((states.shape[0], 1), -2.0, device=states.device))
    else:
        target_net.get_sample_data = lambda states: torch.zeros(
            states.shape[0], act, device=states.device)

    targets = _capture_targets(calc, data, net)
    gamma = sac.TRAIN_CONFIG["GAMMA"]
    alpha = sac.TRAIN_CONFIG["ALPHA"]
    expected = 1.0 + gamma * (3.0 - alpha * (-2.0))
    got = float(targets[0].unique().item())
    assert abs(got - expected) < 1e-4, f"target={got}, expected_soft_bellman={expected}"


def test_soft_bellman_target_stops_bootstrap_on_termination():
    torch.manual_seed(1)
    net = sac.MujocoNormalQNet()
    _zero_policy_and_constant_targets(net, value=3.0)
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    batch = sac.TRAIN_CONFIG["BATCH_SIZE"] + 2
    data = _samples(batch, obs, act, reward=2.0, done=True)
    target_net = calc.calculate_net
    if hasattr(target_net, "get_sample_with_log_prob"):
        target_net.get_sample_with_log_prob = lambda states: (
            torch.zeros(states.shape[0], act, device=states.device),
            torch.full((states.shape[0], 1), -2.0, device=states.device))
    else:
        target_net.get_sample_data = lambda states: torch.zeros(
            states.shape[0], act, device=states.device)

    targets = _capture_targets(calc, data, net)
    assert abs(float(targets[0].unique().item()) - 2.0) < 1e-5


def test_get_calculate_data_log_prob_includes_tanh_jacobian():
    torch.manual_seed(2)
    net = sac.MujocoNormalQNet()
    _zero_policy_and_constant_targets(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    raw = 0.5
    action_value = float(np.tanh(raw))
    states = torch.zeros(3, obs)
    actions = torch.full((3, act), action_value)
    _, log_prob, _ = net.get_calculate_data(states, actions)
    base = torch.distributions.Normal(0.0, 1.0).log_prob(torch.tensor(raw)).item()
    jacobian = -float(np.log(1.0 - action_value ** 2 + 1e-6))
    expected = base + jacobian
    assert log_prob.shape == (3, act)
    assert torch.allclose(log_prob, torch.full_like(log_prob, expected), atol=1e-5), (
        f"got={log_prob[0,0].item()}, expected={expected}"
    )


def test_sac_calculator_respects_explicit_termination_and_truncation_boundaries():
    torch.manual_seed(3)
    net = sac.MujocoNormalQNet()
    _zero_policy_and_constant_targets(net, value=3.0)
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0,
        True,  # legacy done = truncated here
        0.0, 0,
        False, True,  # explicit terminated=False, truncated=True
        np.full(obs, 7.0, np.float32), 0,
    ] for _ in range(300)]
    target_net = calc.calculate_net
    target_net.get_sample_with_log_prob = lambda states: (
        torch.zeros(states.shape[0], act, device=states.device),
        torch.full((states.shape[0], 1), -2.0, device=states.device))
    targets = _capture_targets(calc, samples, net)
    gamma = sac.TRAIN_CONFIG["GAMMA"]
    alpha = sac.TRAIN_CONFIG["ALPHA"]
    expected = 1.0 + gamma * (3.0 - alpha * (-2.0))
    assert len(calc.exps_buffer) == 300
    assert abs(float(targets[0].unique().item()) - expected) < 1e-4
