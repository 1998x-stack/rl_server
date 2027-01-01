"""Independent golden tests for TD3: twin critics, targets, smoothing, delayed actor, Polyak."""
import numpy as np
import pytest
import torch

from rl_server.algorithms.td3 import mujoco_normal as td3


def _zero_module(module):
    with torch.no_grad():
        for p in module.parameters():
            p.zero_()


def _set_constant_q(sequential, value):
    _zero_module(sequential)
    with torch.no_grad():
        sequential[-1].weight.zero_()
        sequential[-1].bias.fill_(float(value))


def _set_constant_actor(module, action):
    _zero_module(module)
    raw = float(np.arctanh(action))
    with torch.no_grad():
        # last Linear precedes Tanh
        module[-2].weight.zero_()
        module[-2].bias.fill_(raw)


def _extended_samples(obs_dim, act_dim, count=300):
    return [[
        np.zeros(obs_dim, np.float32), np.zeros(act_dim, np.float32), 1.0,
        False, 0.0, 0,
        False, True,  # terminated=False, truncated=True
        np.full(obs_dim, 7.0, np.float32), 0,
    ] for _ in range(count)]


def test_td3_structure_has_twin_critics_targets_and_deterministic_actor():
    net = td3.MujocoNormalQNet()
    keys = set(net._modules)
    for required in ("mu", "q1_value", "q2_value",
                     "target_q1_value", "target_q2_value", "mu_target"):
        assert required in keys, f"missing TD3 module {required}; got {sorted(keys)}"
    assert not hasattr(net, "log_std"), "TD3 actor must be deterministic"
    states = torch.randn(3, td3.TRAIN_ENVS[td3.current_env_name].OBS_DIM)
    a1 = net.forward(states)
    a2 = net.forward(states)
    assert torch.equal(a1, a2), "deterministic actor output must be reproducible"


def test_td3_target_policy_smoothing_clips_noise_and_action():
    net = td3.MujocoNormalQNet()
    obs_dim = td3.TRAIN_ENVS[td3.current_env_name].OBS_DIM
    act_dim = td3.TRAIN_ENVS[td3.current_env_name].ACT_DIM
    _set_constant_actor(net.mu_target, 0.8)
    states = torch.zeros(2, obs_dim)
    clip = td3.TRAIN_CONFIG["TARGET_NOISE_CLIP"]
    max_action = td3.TRAIN_CONFIG["MAX_ACTION"]
    noise = torch.tensor([[clip + 5.0] * act_dim, [-(clip + 5.0)] * act_dim])
    smoothed = net.target_policy_action(states, noise=noise)
    assert torch.allclose(smoothed[0], torch.full((act_dim,), 0.8 + clip).clamp(-max_action, max_action))
    assert torch.allclose(smoothed[1], torch.full((act_dim,), 0.8 - clip).clamp(-max_action, max_action))


def test_td3_critic_target_uses_clipped_min_of_twin_target_critics():
    torch.manual_seed(0)
    net = td3.MujocoNormalQNet()
    calc = td3.MujocoNormalQCalculate(net)
    obs_dim = td3.TRAIN_ENVS[td3.current_env_name].OBS_DIM
    act_dim = td3.TRAIN_ENVS[td3.current_env_name].ACT_DIM
    calc.calculate_net.load_state_dict = lambda *a, **k: None
    _set_constant_q(calc.calculate_net.q1_value, 3.0)
    _set_constant_q(calc.calculate_net.q2_value, 5.0)
    _set_constant_q(calc.calculate_net.target_q1_value, 4.0)
    _set_constant_q(calc.calculate_net.target_q2_value, 2.0)
    calc.calculate_net.target_policy_action = lambda next_states, noise=None: torch.zeros(
        next_states.shape[0], act_dim, device=next_states.device)

    captured = []
    original = td3.F.mse_loss

    def spy(pred, target, *a, **k):
        captured.append(target.detach().clone())
        return original(pred, target, *a, **k)

    td3.F.mse_loss = spy
    try:
        grads, version = calc.generate_grads(
            _extended_samples(obs_dim, act_dim), {"TRAIN_VERSION": 0})
    finally:
        td3.F.mse_loss = original

    # target = r + gamma*(1-terminated)*min(target_q1=4,target_q2=2)
    expected = 1.0 + td3.TRAIN_CONFIG["GAMMA"] * 2.0
    assert captured, "critic losses were not computed"
    for target in captured:
        assert abs(float(target.unique().item()) - expected) < 1e-4, (
            f"target={target.unique().tolist()} expected={expected}"
        )
    assert all(g is not None and np.isfinite(g).all() for g in grads[0])


def test_td3_delayed_actor_and_polyak_update_semantics():
    torch.manual_seed(1)
    net = td3.MujocoNormalQNet()
    net.sync_targets()
    params = td3.trainable_parameters(net)
    grads = [np.full(tuple(p.shape), 1e-3, dtype=np.float32) for p in params]

    actor_before = [p.detach().clone() for p in net.mu.parameters()]
    target_actor_before = [p.detach().clone() for p in net.mu_target.parameters()]
    target_q_before = [p.detach().clone() for p in net.target_q1_value.parameters()]

    # version 1 is not a policy-delay step: critic steps, actor doesn't.
    net.update_state(1, grads)
    assert all(torch.equal(b, a) for b, a in zip(
        actor_before, [p.detach() for p in net.mu.parameters()])), "actor updated too early"
    assert all(torch.equal(b, a) for b, a in zip(
        target_actor_before, [p.detach() for p in net.mu_target.parameters()]))
    assert any(not torch.equal(b, a) for b, a in zip(
        target_q_before, [p.detach() for p in net.target_q1_value.parameters()])), (
        "critic targets must Polyak-update every step")

    # version POLICY_DELAY updates actor and its target.
    delay = td3.TRAIN_CONFIG["POLICY_DELAY"]
    for v in range(2, delay + 1):
        actor_pre = [p.detach().clone() for p in net.mu.parameters()]
        net.update_state(v, grads)
    assert any(not torch.equal(b, a) for b, a in zip(
        actor_pre, [p.detach() for p in net.mu.parameters()])), (
        "actor must update on policy delay boundary")
    assert any(not torch.equal(b, a) for b, a in zip(
        target_actor_before, [p.detach() for p in net.mu_target.parameters()])), (
        "target actor must Polyak-update on policy delay boundary")

    # target critic must be exact Polyak blend after one more step.
    tau = td3.TRAIN_CONFIG["TAU"]
    before = [p.detach().clone() for p in net.target_q1_value.parameters()]
    net.update_state(delay + 1, grads)
    online = [p.detach().clone() for p in net.q1_value.parameters()]
    for b, after, o in zip(before, [p.detach() for p in net.target_q1_value.parameters()], online):
        assert torch.allclose(after, (1 - tau) * b + tau * o, atol=1e-5)
