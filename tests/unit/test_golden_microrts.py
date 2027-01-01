"""Independent golden tests for MicroRTS masked categorical and agent contracts."""
import sys
import types

import numpy as np
import pytest
import torch

# gym_microrts is optional / absent on this host; stub only its import surface.
# Tests may run in any order, so always ensure the attributes exist on the
# already-registered stub module objects (other tests register bare stubs).
gm = sys.modules.setdefault("gym_microrts", types.ModuleType("gym_microrts"))
ai = getattr(gm, "microrts_ai", None)
if ai is None:
    ai = types.ModuleType("gym_microrts.microrts_ai")
    gm.microrts_ai = ai
if not hasattr(ai, "coacAI"):
    ai.coacAI = "coacAI"
envs = sys.modules.setdefault("gym_microrts.envs", types.ModuleType("gym_microrts.envs"))
vec_mod = sys.modules.setdefault(
    "gym_microrts.envs.vec_env", types.ModuleType("gym_microrts.envs.vec_env"))
if not hasattr(vec_mod, "MicroRTSVecEnv"):
    vec_mod.MicroRTSVecEnv = object
envs.vec_env = vec_mod

from rl_server.algorithms.ppo.microrts import MaskedCategorical, MicroRTSAgent


def test_all_masked_entropy_matches_sampling_distribution():
    logits = torch.tensor([[0.0, 3.0]], requires_grad=True)
    masks = torch.zeros_like(logits, dtype=torch.bool)
    masked = MaskedCategorical(logits=logits, masks=masks)
    expected = torch.distributions.Categorical(logits=logits).entropy()
    assert torch.allclose(masked.entropy(), expected, atol=1e-6), (
        f"reported={masked.entropy().item()} expected={expected.item()}"
    )
    entropy = masked.entropy().sum()
    entropy.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_partially_masked_entropy_matches_reference():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    masks = torch.tensor([[True, False, True]])
    masked = MaskedCategorical(logits=logits, masks=masks)
    kept = torch.tensor([[1.0, 3.0]])
    expected = torch.distributions.Categorical(logits=kept).entropy()
    assert torch.allclose(masked.entropy(), expected, atol=1e-6)


def test_all_masked_greedy_uses_fallback_logits():
    logits = torch.tensor([[0.0, 3.0]])
    masks = torch.zeros_like(logits, dtype=torch.bool)
    masked = MaskedCategorical(logits=logits, masks=masks)
    assert int(masked.argmax().item()) == 1


def test_entropy_without_masks_matches_categorical():
    logits = torch.tensor([[0.0, 1.0]])
    masked = MaskedCategorical(logits=logits)
    assert torch.allclose(masked.entropy(),
                          torch.distributions.Categorical(logits=logits).entropy())


def test_microrts_agent_initializes_base_stop_hook(monkeypatch):
    import rl_server.algorithms.ppo.microrts as microrts

    class FakeVecEnv:
        def __init__(self, *args, **kwargs):
            pass

        def reset(self):
            return np.zeros((microrts.MODEL_CONFIG["NUM_ENVS"], 10, 10, 27),
                            dtype=np.float32)

        def close(self):
            pass

    monkeypatch.setattr(microrts, "MicroRTSVecEnv", FakeVecEnv)
    agent = MicroRTSAgent(sample_net=object(), is_checker=False)
    assert hasattr(agent, "should_stop") and agent.should_stop is None
    agent.should_stop = lambda: True
    assert agent._stop_requested() is True
