"""MuJoCo env selection must be explicit/fail-closed and cover supported envs."""
import os
import subprocess
import sys

import pytest

MODULES = [
    "rl_server.algorithms.ppo.mujoco_normal",
    "rl_server.algorithms.ppo.mujoco_beta",
    "rl_server.algorithms.sac.mujoco_normal",
    "rl_server.algorithms.td3.mujoco_normal",
]


def _run(module, env_value=None):
    code = (
        "import json\n"
        f"import {module} as m\n"
        "print(json.dumps({'current': m.current_env_name, "
        "'ids': {k: v.ENV_NAME for k, v in m.TRAIN_ENVS.items()}, "
        "'obs_space': list(m.MODEL_CONFIG['OBS_SPACE']), "
        "'act_shape': list(m.MODEL_CONFIG['ACTION_SHAPE'].shape)}))\n"
    )
    env = dict(os.environ)
    env.pop("RL_MUJOCO_ENV", None)
    if env_value is not None:
        env["RL_MUJOCO_ENV"] = env_value
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run([sys.executable, "-c", code], env=env, text=True,
                         capture_output=True, check=True)
    import json
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", MODULES)
def test_inverted_pendulum_selectable_and_shapes_match(module):
    data = _run(module, "InvertedPendulum")
    assert data["current"] == "InvertedPendulum"
    assert data["ids"]["InvertedPendulum"] == "InvertedPendulum-v4"
    assert data["obs_space"] == [4]
    assert data["act_shape"] == [1]


@pytest.mark.parametrize("module", MODULES)
def test_unknown_mujoco_env_fails_closed(module):
    with pytest.raises(subprocess.CalledProcessError):
        _run(module, "DoesNotExist")


@pytest.mark.parametrize("module", MODULES)
def test_default_mujoco_env_preserved_without_override(module):
    data = _run(module, None)
    assert data["current"] in {"Pusher", "Swimmer"}
    assert data["ids"]["Swimmer"] == "Swimmer-v4"
    assert data["ids"]["InvertedPendulum"] == "InvertedPendulum-v4"
