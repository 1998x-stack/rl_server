"""Independent numerical safety tests: non-finite outputs fail closed, extreme ratios stay finite."""
import numpy as np
import pytest
import torch

from rl_server.algorithms.ppo import mujoco_normal as ppo
from rl_server.algorithms.sac import mujoco_normal as sac
from rl_server.algorithms.td3 import mujoco_normal as td3


def test_ppo_extreme_logprob_ratio_keeps_gradients_finite():
    torch.manual_seed(0)
    net = ppo.MujocoNormalNet()
    calc = ppo.MujocoNormalCalculate(net)
    obs = ppo.TRAIN_ENVS[ppo.current_env_name].OBS_DIM
    act = ppo.TRAIN_ENVS[ppo.current_env_name].ACT_DIM
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
        np.full(act, -100.0, np.float32), 0,
        False, False, np.zeros(obs, np.float32), 0,
    ] for _ in range(3)]
    grads, _ = calc.generate_grads(samples, {"TRAIN_VERSION": 0})
    assert all(g is not None and np.isfinite(g).all() for g in grads[0])


def test_ppo_nonfinite_logprob_fails_closed():
    torch.manual_seed(0)
    net = ppo.MujocoNormalNet()
    calc = ppo.MujocoNormalCalculate(net)
    obs = ppo.TRAIN_ENVS[ppo.current_env_name].OBS_DIM
    act = ppo.TRAIN_ENVS[ppo.current_env_name].ACT_DIM
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
        np.full(act, np.nan, np.float32), 0,
        False, False, np.zeros(obs, np.float32), 0,
    ] for _ in range(3)]
    with pytest.raises(FloatingPointError):
        calc.generate_grads(samples, {"TRAIN_VERSION": 0})


def test_sac_nonfinite_logprob_fails_closed():
    torch.manual_seed(0)
    net = sac.MujocoNormalQNet()
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
        0.0, 0, False, False, np.zeros(obs, np.float32), 0,
    ] for _ in range(300)]
    calc.calculate_net.get_sample_with_log_prob = lambda states: (
        torch.zeros(states.shape[0], act, device=states.device),
        torch.full((states.shape[0], 1), float("nan"), device=states.device))
    with pytest.raises(FloatingPointError):
        calc.generate_grads(samples, {"TRAIN_VERSION": 0})


def test_td3_nonfinite_target_fails_closed():
    torch.manual_seed(0)
    net = td3.MujocoNormalQNet()
    calc = td3.MujocoNormalQCalculate(net)
    obs = td3.TRAIN_ENVS[td3.current_env_name].OBS_DIM
    act = td3.TRAIN_ENVS[td3.current_env_name].ACT_DIM
    samples = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
        0.0, 0, False, False, np.zeros(obs, np.float32), 0,
    ] for _ in range(300)]
    calc.calculate_net.target_policy_action = lambda next_states, noise=None: torch.full(
        (next_states.shape[0], act), float("nan"), device=next_states.device)
    with pytest.raises(FloatingPointError):
        calc.generate_grads(samples, {"TRAIN_VERSION": 0})


def test_validate_finite_gradients_helper():
    from rl_server.core.optim import validate_finite_gradients
    validate_finite_gradients([np.ones((2,), np.float32)], "ok")
    with pytest.raises(FloatingPointError):
        validate_finite_gradients([np.array([np.nan], np.float32)], "nan")
    with pytest.raises(FloatingPointError):
        validate_finite_gradients([None], "none")
