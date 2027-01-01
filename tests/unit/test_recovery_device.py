"""Device-selection contract: explicit CPU choice must propagate and be the default."""
import importlib

import pytest
import torch


MODULE_ENVS = [
    ("rl_server.algorithms.ppo.mujoco_normal", "MujocoNormal"),
    ("rl_server.algorithms.ppo.mujoco_beta", "MujocoBeta"),
    ("rl_server.algorithms.ppo.microrts", "MicroRTS"),
    ("rl_server.algorithms.sac.mujoco_normal", "SACMujocoNormal"),
    ("rl_server.algorithms.td3.mujoco_normal", "TD3MujocoNormal"),
    ("rl_server.algorithms.dqn.atari", "DQNAtari"),
]


@pytest.mark.parametrize("module_name,env_name", MODULE_ENVS)
def test_algorithm_device_config_defaults_to_cpu(module_name, env_name):
    module = importlib.import_module(module_name)
    assert torch.device(module.MODEL_CONFIG["DEVICE"]).type == "cpu"


@pytest.mark.parametrize("module_name,env_name", MODULE_ENVS)
def test_set_device_updates_the_config_dict_used_by_init(module_name, env_name):
    from rl_server.algorithms import set_device

    module = importlib.import_module(module_name)
    original = module.MODEL_CONFIG["DEVICE"]
    try:
        module.MODEL_CONFIG["DEVICE"] = torch.device("cuda:3")
        set_device(env_name, "cpu")
        assert torch.device(module.MODEL_CONFIG["DEVICE"]) == torch.device("cpu")
    finally:
        module.MODEL_CONFIG["DEVICE"] = original


def test_set_device_sets_legacy_global_for_dqn():
    from rl_server.algorithms import set_device
    from rl_server.algorithms.dqn import network

    original = network.MODEL_CONFIG_DEVICE
    try:
        network.MODEL_CONFIG_DEVICE = torch.device("cuda:2")
        set_device("DQNGymClassic", "cpu")
        assert torch.device(network.MODEL_CONFIG_DEVICE) == torch.device("cpu")
    finally:
        network.MODEL_CONFIG_DEVICE = original


def test_sac_calculator_uses_cpu_under_cpu_config():
    from rl_server.algorithms.sac.mujoco_normal import (
        MODEL_CONFIG, MujocoNormalQCalculate, MujocoNormalQNet,
    )

    original = MODEL_CONFIG["DEVICE"]
    MODEL_CONFIG["DEVICE"] = torch.device("cpu")
    try:
        calc = MujocoNormalQCalculate(MujocoNormalQNet())
        assert calc.device == torch.device("cpu")
        assert all(p.device.type == "cpu" for p in calc.calculate_net.parameters())
    finally:
        MODEL_CONFIG["DEVICE"] = original
