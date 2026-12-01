"""Focused mathematical contract tests for SAC."""
import torch
import numpy as np

from rl_server.algorithms.sac.mujoco_normal import (
    MujocoNormalQCalculate,
    MujocoNormalQNet,
    TRAIN_CONFIG,
    TRAIN_ENVS,
    compute_sac_target,
    current_env_name,
)
from rl_server.core.messages import Transition


def test_sac_target_does_not_bootstrap_terminal_transitions():
    rewards = torch.tensor([1.0, 1.0])
    dones = torch.tensor([True, False])
    next_q = torch.tensor([[10.0], [10.0]])

    target = compute_sac_target(rewards, dones, next_q, gamma=0.9)

    assert torch.allclose(target, torch.tensor([[1.0], [10.0]]))


def test_sac_learner_produces_policy_and_q_gradients():
    obs_dim = TRAIN_ENVS[current_env_name].OBS_DIM
    act_dim = TRAIN_ENVS[current_env_name].ACT_DIM
    samples = [
        Transition(
            state=np.random.randn(obs_dim).astype(np.float32),
            action=np.tanh(np.random.randn(act_dim)).astype(np.float32),
            reward=float(np.random.randn()),
            terminated=index % 31 == 0,
            truncated=False,
            next_state=np.random.randn(obs_dim).astype(np.float32),
            model_version=0,
        )
        for index in range(TRAIN_CONFIG['BATCH_SIZE'])
    ]
    learner = MujocoNormalQCalculate(MujocoNormalQNet())

    gradients, version = learner.generate_grads(samples, {'TRAIN_VERSION': 0})

    assert version == 0
    assert len(gradients) == 1
    assert all(gradient is not None for gradient in gradients[0])
    assert any(np.any(gradient != 0) for gradient in gradients[0])
