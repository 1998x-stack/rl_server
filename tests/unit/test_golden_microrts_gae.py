"""Independent golden test for MicroRTS all-transition GAE and trainer metrics."""
import sys
import types

import numpy as np
import torch

if "gym_microrts" not in sys.modules:
    sys.modules["gym_microrts"] = types.ModuleType("gym_microrts")
gm = sys.modules["gym_microrts"]
ai = getattr(gm, "microrts_ai", None)
if ai is None:
    ai = types.ModuleType("gym_microrts.microrts_ai")
    gm.microrts_ai = ai
if not hasattr(ai, "coacAI"):
    ai.coacAI = "coacAI"
sys.modules.setdefault("gym_microrts.envs", types.ModuleType("gym_microrts.envs"))
vec_mod = sys.modules.setdefault(
    "gym_microrts.envs.vec_env", types.ModuleType("gym_microrts.envs.vec_env"))
if not hasattr(vec_mod, "MicroRTSVecEnv"):
    vec_mod.MicroRTSVecEnv = object

from rl_server.algorithms.ppo import microrts
from rl_server.core.optim import trainable_parameters


def test_microrts_gae_includes_final_transition_and_metrics():
    torch.manual_seed(0)
    share = microrts.MicroRTSNet()
    calc = microrts.MicroRTSCalculate(share)
    param = next(calc.calculate_net.parameters())

    def fake_values(state_t, actions=None, masks=None):
        t = state_t.shape[0]
        zero = param.sum() * 0.0
        bins = len(microrts.ACTION_SPACE)
        log_probs = torch.zeros(t, bins, device=state_t.device) + zero
        entropy = torch.zeros(t, bins, device=state_t.device) + zero
        values = torch.zeros(t, device=state_t.device) + zero
        return log_probs, entropy, values

    calc.calculate_net.get_prob_entropy_value = fake_values
    mask_dim = sum(microrts.ACTION_SPACE)
    state = np.zeros((10, 10, 27), np.float32)
    next_state = np.zeros((10, 10, 27), np.float32)
    samples = []
    for reward in (1.0, 100.0):
        samples.append([
            state, np.zeros(len(microrts.ACTION_SPACE), np.int64), reward,
            np.ones(mask_dim, np.float32), False,
            np.zeros(len(microrts.ACTION_SPACE), np.float32), 0,
            False, False, next_state, 0,
        ])
    model_dict = {"TRAIN_VERSION": 0}
    grads, version = calc.generate_grads(samples, model_dict)

    gamma = microrts.TRAIN_CONFIG["GAMMA"]
    lam = microrts.TRAIN_CONFIG["GAE_LAMBDA"]
    returns = np.array([1.0 + gamma * lam * 100.0, 100.0])
    expected_value_loss = float(np.mean(returns ** 2))
    metrics = model_dict.get("trainer_metrics")
    assert metrics is not None, "MicroRTS must expose trainer metrics"
    assert "value_loss" in metrics and abs(metrics["value_loss"] - expected_value_loss) < 1e-2, (
        f"value_loss={metrics.get('value_loss')} expected={expected_value_loss}"
    )
    assert "policy_loss" in metrics and "entropy" in metrics and "gradient_norm" in metrics
    assert version == 0
    assert len(grads[0]) == len(trainable_parameters(calc.calculate_net))
    assert all(g is not None and np.isfinite(g).all() for g in grads[0])
