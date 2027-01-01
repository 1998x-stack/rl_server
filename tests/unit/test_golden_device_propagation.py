"""Device/dtype propagation tests that never allocate a real GPU (uses meta/cpu)."""
import numpy as np
import pytest
import torch

from rl_server.algorithms import create_net
from rl_server.algorithms.dqn.agent import DQNGymClassicAgent
from rl_server.core.optim import get_cached_adam


def test_create_net_honors_configured_device(monkeypatch):
    from rl_server.algorithms.ppo import mujoco_normal
    monkeypatch.delenv("RL_SERVER_DEVICE", raising=False)
    monkeypatch.setitem(mujoco_normal.MODEL_CONFIG, "DEVICE", torch.device("meta"))
    net = create_net("MujocoNormal")
    assert next(net.parameters()).device.type == "meta"


def test_create_net_honors_env_device_for_spawned_workers(monkeypatch):
    from rl_server.algorithms.ppo import mujoco_normal
    monkeypatch.setitem(mujoco_normal.MODEL_CONFIG, "DEVICE", torch.device("cpu"))
    monkeypatch.setenv("RL_SERVER_DEVICE", "meta")
    net = create_net("MujocoNormal")
    assert next(net.parameters()).device.type == "meta"


def test_dqn_agent_moves_inputs_to_network_device(monkeypatch):
    class MetaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.empty(1, device="meta"))
            self.seen_device = None

        def forward(self, states):
            self.seen_device = states.device.type
            return torch.zeros(states.shape[0], dtype=torch.long, device="cpu")

    agent = DQNGymClassicAgent.__new__(DQNGymClassicAgent)
    agent.sample_net = MetaNet()
    agent.epsilon = 0.0
    agent.ACT_DIM = 2
    actions = agent._get_sample_actions(np.zeros((2, 4), dtype=np.float32))
    assert actions.tolist() == [0, 0]
    assert agent.sample_net.seen_device == "meta"


def test_optimizer_state_dtype_matches_parameter_dtype():
    class Float64Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))

    net = Float64Net()
    opt = get_cached_adam(net, "main", [net.p], 1e-2)
    net.p.grad = torch.ones_like(net.p)
    opt.step()
    state = opt.state[net.p]
    assert state["exp_avg"].dtype == torch.float64
    assert state["exp_avg_sq"].dtype == torch.float64
    assert state["exp_avg"].device == net.p.device
