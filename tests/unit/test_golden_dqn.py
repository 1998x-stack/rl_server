"""Independent golden tests for DQN Dueling Q-value decomposition."""
import numpy as np
import torch

from rl_server.algorithms.dqn.network import DQNGymClassicNet


def _manual_dueling_q(net, states):
    """Hand-computed Dueling decomposition centered per state over actions."""
    with torch.no_grad():
        features = net.network(states)
        value = net.value(features)
        advantage = net.advantage(features)
        centered = advantage - advantage.mean(dim=-1, keepdim=True)
        return value + centered


def test_dueling_q_values_match_manual_per_state_centering():
    torch.manual_seed(0)
    net = DQNGymClassicNet()
    states = torch.randn(5, 4)
    expected = _manual_dueling_q(net, states)
    got = net.get_q_values(states)
    assert torch.allclose(got, expected, atol=1e-5)


def test_dueling_q_values_are_invariant_to_unrelated_batch_rows():
    torch.manual_seed(1)
    net = DQNGymClassicNet()
    state = torch.randn(1, 4)
    unrelated = torch.randn(1, 4) * 100.0
    alone = net.get_q_values(state)
    batched = net.get_q_values(torch.cat([state, unrelated], dim=0))[:1]
    assert torch.allclose(alone, batched, atol=1e-5), (
        f"unrelated row changed Q: alone={alone.tolist()} batched={batched.tolist()}"
    )


def test_dueling_q_row_mean_centering_property():
    torch.manual_seed(2)
    net = DQNGymClassicNet()
    states = torch.randn(4, 4)
    with torch.no_grad():
        q = net.get_q_values(states)
        features = net.network(states)
        value = net.value(features).expand_as(q)
        # Q(s,a) - V(s) must have zero mean over actions for every row.
        residual_mean = (q - value).mean(dim=-1)
    assert torch.allclose(residual_mean, torch.zeros_like(residual_mean), atol=1e-5)
