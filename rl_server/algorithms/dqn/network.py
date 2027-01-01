# -*- coding: utf-8 -*-
"""经典 Gym 控制环境的 Dueling DQN 网络定义。

环境维度与隐藏层规模由 ``TRAIN_ENVS`` 与全局 ``current_env_name`` 决定。
"""
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from types import SimpleNamespace

from rl_server.core.base import AlgoBaseNet, layer_init
from rl_server.core.optim import assign_gradients, get_cached_adam, trainable_parameters

TRAIN_ENVS = {
    'CartPole': SimpleNamespace(**{
        'ENV_NAME': "CartPole-v1",
        'OBS_DIM': 4,
        'ACT_DIM': 2,
        'HIDDEN_DIM': 16
    }),
    'MountainCar': SimpleNamespace(**{
        'ENV_NAME': "MountainCar-v1",
        'OBS_DIM': 2,
        'ACT_DIM': 3,
        'HIDDEN_DIM': 32
    }),
    'Acrobot': SimpleNamespace(**{
        'ENV_NAME': "Acrobot-v1",
        'OBS_DIM': 6,
        'ACT_DIM': 3,
        'HIDDEN_DIM': 64
    }),
    'Pendulum': SimpleNamespace(**{
        'ENV_NAME': "Pendulum-v1",
        'OBS_DIM': 3,
        'ACT_DIM': 1,
        'HIDDEN_DIM': 64
    }),
    'LunarLander': SimpleNamespace(**{
        'ENV_NAME': "LunarLander-v2",
        'OBS_DIM': 8,
        'ACT_DIM': 4,
        'HIDDEN_DIM': 128
    })
}

current_env_name = 'CartPole'

@dataclass(frozen=True)
class DQNTrainingConfig:
    GAMMA: float = 0.99
    BATCH_SIZE: int = 256
    LEARNING_RATE: float = 2.5e-4
    epsilon: float = 0.01

TRAIN_CONFIG = DQNTrainingConfig()

@dataclass(frozen=True)
class DQNModelConfig:
    NUM_ENVS: int = 32
    NUM_STEPS: int = 512
    OBS_SPACE: tuple = (4,)
    ACTION_SHAPE: list = field(default_factory=lambda: [2])

# DEVICE is kept as a separate mutable module-level variable (not in frozen dataclass)
# because set_device() in algorithms/__init__.py modifies it at runtime
MODEL_CONFIG_DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODEL_CONFIG = DQNModelConfig()

MAX_BUFFER_SIZE = 100000


class DQNGymClassicNet(AlgoBaseNet):
    """Dueling 结构：共享骨干 + 状态价值头 + 优势头，输出各动作 Q 值。"""

    def __init__(self):
        super(DQNGymClassicNet, self).__init__()

        obs_dim = TRAIN_ENVS[current_env_name].OBS_DIM
        act_dim = TRAIN_ENVS[current_env_name].ACT_DIM
        hide_dim = TRAIN_ENVS[current_env_name].HIDDEN_DIM

        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
        )

        # Dueling DQN
        self.value = layer_init(nn.Linear(hide_dim, 1))
        self.advantage = layer_init(nn.Linear(hide_dim, act_dim))

    def get_q_values(self, states):
        """计算每个动作上的 Q 值（Dueling 分解后还原为 Q(s,a)）。"""
        out = self.network(states)
        advantage = self.advantage(out)
        value = self.value(out)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)

    def forward(self, states):
        """贪心动作：返回 Q 最大维度的索引。"""
        q_values = self.get_q_values(states)
        action = torch.argmax(q_values, dim=-1)
        return action

    def update_state(self, version, grads_buffer):
        params = trainable_parameters(self)
        # Adam 必须复用：每次新建会把矩估计清零，等于退化为 sign-SGD。
        train_optim = get_cached_adam(self, 'main', params, TRAIN_CONFIG.LEARNING_RATE)
        train_optim.zero_grad()
        assign_gradients(params, grads_buffer)
        train_optim.step()

    
