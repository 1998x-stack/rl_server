"""Mathematical and update-schedule contracts for TD3."""
import numpy as np
import torch

from rl_server.algorithms.td3.mujoco_normal import (
    MujocoNormalQCalculate,
    MujocoNormalQNet,
    TRAIN_CONFIG,
    TRAIN_ENVS,
    current_env_name,
)
from rl_server.core.messages import Transition


def test_td3_has_independent_twin_critics():
    net = MujocoNormalQNet()
    assert net.q1 is not net.q2
    assert not any(
        first is second
        for first, second in zip(net.q1.parameters(), net.q2.parameters())
    )


def test_td3_central_update_delays_actor():
    net = MujocoNormalQNet()
    gradients = [np.ones(tuple(parameter.shape), np.float32) for parameter in net.parameters()]
    actor_before = [parameter.detach().clone() for parameter in net.actor.parameters()]
    critic_before = [parameter.detach().clone() for parameter in net.q1.parameters()]

    net.update_state(1, gradients)

    assert all(
        torch.allclose(before, after)
        for before, after in zip(actor_before, net.actor.parameters())
    )
    assert any(
        not torch.allclose(before, after)
        for before, after in zip(critic_before, net.q1.parameters())
    )


def test_td3_learner_produces_complete_gradients():
    environment = TRAIN_ENVS[current_env_name]
    samples = [
        Transition(
            state=np.random.randn(environment.OBS_DIM).astype(np.float32),
            action=np.tanh(np.random.randn(environment.ACT_DIM)).astype(np.float32),
            reward=float(np.random.randn()),
            terminated=index % 29 == 0,
            truncated=False,
            next_state=np.random.randn(environment.OBS_DIM).astype(np.float32),
            model_version=0,
        )
        for index in range(TRAIN_CONFIG['BATCH_SIZE'])
    ]
    learner = MujocoNormalQCalculate(MujocoNormalQNet())

    gradients, version = learner.generate_grads(samples, {'TRAIN_VERSION': 0})

    assert version == 0
    assert all(gradient is not None for gradient in gradients[0])
