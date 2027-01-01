"""Independent trajectory contract tests: explicit boundaries, next obs, version provenance."""
import queue
import types

import numpy as np
import pytest
import torch

from rl_server.core.buffers import ExperienceBuffer
from rl_server.workers.sampler import SamplerWorker


class FakeEnv:
    def __init__(self, obs_dim, terminated=False, truncated=True, final_value=9.0):
        self.obs_dim = obs_dim
        self.terminated = terminated
        self.truncated = truncated
        self.final_value = final_value
        self.step_calls = 0
        self.reset_calls = 0

    def step(self, _action):
        self.step_calls += 1
        return (np.full(self.obs_dim, self.final_value, dtype=np.float32),
                1.0, self.terminated, self.truncated, {})

    def reset(self):
        self.reset_calls += 1
        return np.full(self.obs_dim, 2.0, dtype=np.float32), {}


def _make_agent(agent_cls, obs_dim, act_dim, kind):
    agent = agent_cls.__new__(agent_cls)
    agent.envs = [FakeEnv(obs_dim)]
    agent.states = [np.zeros(obs_dim, dtype=np.float32)]
    agent.num_envs = 1
    agent.num_steps = 1
    if kind == "normal":
        agent._get_sample_actions = lambda states: (
            np.zeros((len(states), act_dim), np.float32),
            np.zeros((len(states), act_dim), np.float32))
    elif kind == "beta":
        agent._get_sample_actions = lambda states: (
            np.full((len(states), act_dim), 0.5, np.float32),
            np.zeros((len(states), act_dim), np.float32),
            np.zeros((len(states), act_dim), np.float32))
    elif kind == "sac":
        agent._get_sample_actions = lambda states: np.zeros(
            (len(states), act_dim), np.float32)
    return agent


def _make_checker_agent(agent_cls, obs_dim, act_dim, kind):
    agent = agent_cls.__new__(agent_cls)
    env = FakeEnv(obs_dim)
    agent.envs = env
    agent.states = np.zeros(obs_dim, dtype=np.float32)
    agent.should_stop = lambda: env.step_calls >= 3
    if kind == "normal":
        agent._get_single_action = lambda s: (np.zeros(act_dim, np.float32),
                                               np.zeros(act_dim, np.float32))
    elif kind == "beta":
        agent._get_single_action = lambda s: (np.zeros(act_dim, np.float32),
                                               np.zeros(act_dim, np.float32),
                                               np.zeros(act_dim, np.float32))
    elif kind == "sac":
        agent._get_single_action = lambda s: (np.zeros(act_dim, np.float32),
                                               np.zeros(act_dim, np.float32))
    return agent, env


@pytest.mark.parametrize("agent_name,module_name,kind", [
    ("MujocoNormalAgent", "rl_server.algorithms.ppo.mujoco_normal", "normal"),
    ("MujocoBetaAgent", "rl_server.algorithms.ppo.mujoco_beta", "beta"),
    ("MujocoNormalQAgent", "rl_server.algorithms.sac.mujoco_normal", "sac"),
    ("MujocoNormalQAgent", "rl_server.algorithms.td3.mujoco_normal", "normal"),
])
def test_continuous_agent_preserves_truncation_and_final_observation(agent_name, module_name, kind):
    import importlib
    module = importlib.import_module(module_name)
    agent_cls = getattr(module, agent_name)
    obs_dim = module.TRAIN_ENVS[module.current_env_name].OBS_DIM
    act_dim = module.TRAIN_ENVS[module.current_env_name].ACT_DIM
    agent = _make_agent(agent_cls, obs_dim, act_dim, kind)
    rows = agent.sample_multi_envs({"TRAIN_VERSION": 5})
    sample = rows[0][0]
    assert len(sample) >= 10, f"extended sample expected, got {len(sample)} fields"
    assert bool(sample[6]) is False, "terminated must be False"
    assert bool(sample[7]) is True, "truncated must be True"
    assert np.array_equal(np.asarray(sample[8]), np.full(obs_dim, 9.0, np.float32))
    assert int(sample[9]) == 5
    assert np.array_equal(agent.states[0], np.full(obs_dim, 2.0, np.float32))


@pytest.mark.parametrize("agent_name,module_name,kind", [
    ("MujocoNormalAgent", "rl_server.algorithms.ppo.mujoco_normal", "normal"),
    ("MujocoBetaAgent", "rl_server.algorithms.ppo.mujoco_beta", "beta"),
    ("MujocoNormalQAgent", "rl_server.algorithms.sac.mujoco_normal", "sac"),
    ("MujocoNormalQAgent", "rl_server.algorithms.td3.mujoco_normal", "normal"),
])
def test_continuous_checker_stops_and_resets_on_truncation(agent_name, module_name, kind):
    import importlib
    module = importlib.import_module(module_name)
    agent_cls = getattr(module, agent_name)
    obs_dim = module.TRAIN_ENVS[module.current_env_name].OBS_DIM
    act_dim = module.TRAIN_ENVS[module.current_env_name].ACT_DIM
    agent, env = _make_checker_agent(agent_cls, obs_dim, act_dim, kind)
    result = agent.check_single_env()
    assert result is not None, "truncated episode must count as a completed evaluation"
    assert env.step_calls == 1
    assert float(result["sum_rewards"]) == pytest.approx(1.0)
    assert env.reset_calls >= 1


def test_dqn_classic_preserves_explicit_boundaries_and_final_obs():
    from rl_server.algorithms.dqn.agent import DQNGymClassicAgent
    agent = DQNGymClassicAgent.__new__(DQNGymClassicAgent)
    agent.envs = [FakeEnv(4)]
    agent.states = [np.zeros(4, dtype=np.float32)]
    agent.num_envs = 1
    agent.num_steps = 1
    agent._get_sample_actions = lambda states: np.zeros(len(states), dtype=np.int64)
    rows = agent.sample_multi_envs({"TRAIN_VERSION": 5})
    sample = rows[0][0]
    assert len(sample) >= 9
    assert bool(sample[3]) is True, "legacy done remains term|trunc for compatibility"
    assert bool(sample[5]) is False, "explicit terminated must be False"
    assert bool(sample[6]) is True, "explicit truncated must be True"
    assert np.array_equal(np.asarray(sample[7]), np.full(4, 9.0, np.float32))
    assert int(sample[8]) == 5
    assert np.array_equal(agent.states[0], np.full(4, 2.0, np.float32))


def test_dqn_calculator_uses_explicit_next_obs_and_termination_only_for_bootstrap():
    from rl_server.algorithms.dqn.calculator import DQNGymClassicCalculate
    from rl_server.algorithms.dqn.network import DQNGymClassicNet

    share = DQNGymClassicNet()
    calc = DQNGymClassicCalculate(share)
    calc.num_repeat = 1
    base = sum(p.sum() for p in calc.calculate_net.parameters()) * 0.0
    calc.calculate_net.get_q_values = lambda states: states[:, :1].expand(-1, 2) + base
    calc.target_net.get_q_values = lambda states: states[:, :1].expand(-1, 2)
    samples = []
    for i in range(300):
        terminated = i < 150
        truncated = not terminated
        samples.append([
            np.zeros(4, np.float32), 0, 1.0, True, 0,
            terminated, truncated, np.full(4, 7.0, np.float32), 0,
        ])
    captured = []
    original = torch.nn.functional.mse_loss

    def spy(pred, target, *a, **k):
        captured.append(target.detach().clone())
        return original(pred, target, *a, **k)

    torch.nn.functional.mse_loss = spy
    try:
        calc.generate_grads(samples, {"TRAIN_VERSION": 0})
    finally:
        torch.nn.functional.mse_loss = original

    assert len(calc.exps_buffer) == 300, "explicit next observations allow all T transitions"
    target = captured[0]
    expected_trunc = 1.0 + 0.99 * 7.0
    assert torch.allclose(torch.tensor([target.max().item()]), torch.tensor([expected_trunc]), atol=1e-4)
    assert torch.allclose(torch.tensor([target.min().item()]), torch.tensor([1.0]), atol=1e-4)


def test_sampler_envelope_uses_embedded_behavior_version():
    log = types.SimpleNamespace(log_info=lambda *a, **k: None,
                                info_throttled=lambda *a, **k: None)
    for exps in (
        [[None, None, None, None, 3]],  # legacy DQN layout, embedded version at index 4
        [[None, None, None, None, 0.0, 3]],  # legacy PPO layout index 5
        [[None, None, None, True, 0.0, 3, False, True, None, 3]],  # extended layout index 9
    ):
        q = queue.Queue()
        worker = SamplerWorker.__new__(SamplerWorker)
        worker.model_dict = {"TRAIN_VERSION": 9, "is_exit": False}
        worker.sample_queue = q
        worker.sampler_id = 0
        worker.log = log
        assert worker._put_with_exit(exps) is True
        item = q.get_nowait()
        assert item["sample_version"] == 3, (
            f"envelope relabeled to {item['sample_version']} instead of embedded 3"
        )
