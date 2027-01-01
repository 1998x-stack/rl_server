"""Independent golden tests for DQN target sync, per-env exploration, PPO grads contract."""
import numpy as np
import torch

from rl_server.algorithms.dqn.agent import DQNGymClassicAgent
from rl_server.algorithms.dqn.calculator import DQNGymClassicCalculate
from rl_server.algorithms.dqn.network import DQNGymClassicNet
from rl_server.core.optim import trainable_parameters


def _legacy_dqn_samples(n=4):
    state = np.zeros(4, dtype=np.float32)
    return [[state, 0, 1.0, False, 0] for _ in range(n)]


def test_dqn_target_sync_follows_global_train_version_not_local_counter():
    share = DQNGymClassicNet()
    with torch.no_grad():
        for p in share.parameters():
            p.fill_(5.0)
    calc = DQNGymClassicCalculate(share)
    calc.batch_size = 2
    calc.num_repeat = 1
    assert all(torch.allclose(p, torch.full_like(p, 5.0))
               for p in calc.target_net.parameters()), "target must initialize from share model"

    samples = _legacy_dqn_samples(4)
    with torch.no_grad():
        for p in share.parameters():
            p.fill_(1.0)
    calc.generate_grads(samples, {"TRAIN_VERSION": 9})
    assert all(torch.allclose(p, torch.full_like(p, 5.0))
               for p in calc.target_net.parameters()) and not all(
        torch.allclose(p, torch.full_like(p, 0.0)) for p in calc.target_net.parameters())

    calc.generate_grads(samples, {"TRAIN_VERSION": 10})
    assert all(torch.allclose(p, torch.full_like(p, 1.0))
               for p in calc.target_net.parameters()), "sync must occur on global version 10"

    with torch.no_grad():
        for p in share.parameters():
            p.fill_(2.0)
    calc.generate_grads(samples, {"TRAIN_VERSION": 11})
    assert all(torch.allclose(p, torch.full_like(p, 1.0))
               for p in calc.target_net.parameters()), "no sync on version 11"

    calc.generate_grads(samples, {"TRAIN_VERSION": 20})
    assert all(torch.allclose(p, torch.full_like(p, 2.0))
               for p in calc.target_net.parameters()), "sync on global version 20"


def test_dqn_epsilon_exploration_is_independent_per_env(monkeypatch):
    agent = DQNGymClassicAgent.__new__(DQNGymClassicAgent)
    agent.ACT_DIM = 2
    agent.epsilon = 0.5
    agent.sample_net = lambda states: torch.zeros(states.shape[0], dtype=torch.long)

    calls = {"random_sizes": []}

    def fake_random(size=None):
        calls["random_sizes"].append(size)
        if size is None:
            return 0.9  # scalar path (old coupled implementation): greedy
        return np.array([0.1, 0.9])  # independent per-row: row0 random, row1 greedy

    monkeypatch.setattr(np.random, "random", fake_random)
    monkeypatch.setattr(np.random, "choice", lambda a, size=None: np.ones(size or 1, dtype=np.int64))
    states = np.zeros((2, 4), dtype=np.float32)
    actions = agent._get_sample_actions(states)
    assert actions.tolist() == [1, 0], f"expected independent exploration [1,0], got {actions.tolist()}"
    assert None not in calls["random_sizes"], "exploration must draw per-environment mask"


def test_ppo_normal_grads_follow_trainable_parameters_contract(monkeypatch):
    from rl_server.algorithms.ppo import mujoco_normal as ppo

    torch.manual_seed(0)
    net = ppo.MujocoNormalNet()
    calc = ppo.MujocoNormalCalculate(net)
    obs = ppo.TRAIN_ENVS[ppo.current_env_name].OBS_DIM
    act = ppo.TRAIN_ENVS[ppo.current_env_name].ACT_DIM
    calc.calculate_net.log_std.requires_grad_(False)
    calc.calculate_net.load_state_dict = lambda *a, **k: None
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
        np.zeros(act, np.float32), 0, False, False, np.zeros(obs, np.float32), 0,
    ] for _ in range(5)]
    grads, version = calc.generate_grads(samples, {"TRAIN_VERSION": 0})
    expected = len(trainable_parameters(calc.calculate_net))
    assert len(grads[0]) == expected
    assert all(g is not None for g in grads[0])
