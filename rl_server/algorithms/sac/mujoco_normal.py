# -*- coding: utf-8 -*-
"""MuJoCo 连续控制上的 SAC：双 Q 网络、高斯策略与温度参数。
"""
import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
from gymnasium.spaces.box import Box
from torch.distributions.normal import Normal
from torch.nn import functional as F
from types import SimpleNamespace

from rl_server.core.base import AlgoBaseNet, AlgoBaseAgent, AlgoBaseCalculate, layer_init
from rl_server.core.noisy import NoisyLinear
from rl_server.core.buffers import Experience, ExperienceBuffer
from rl_server.core.messages import Transition

TRAIN_ENVS = {
    'Swimmer': SimpleNamespace(**{
        'ENV_NAME': "Swimmer-v4",
        'OBS_DIM': 8,
        'ACT_DIM': 2,
        'HIDDEN_DIM': 32,
        'USE_NOISE': True
    }),
    'HalfCheetah': SimpleNamespace(**{
        'ENV_NAME': "HalfCheetah-v4",
        'OBS_DIM': 17,
        'ACT_DIM': 6,
        'HIDDEN_DIM': 64,
        'USE_NOISE': True
    }),
    'Ant': SimpleNamespace(**{
        'ENV_NAME': "Ant-v4",
        'OBS_DIM': 27,
        'ACT_DIM': 8,
        'HIDDEN_DIM': 256,
        'USE_NOISE': True
    }),
    'Hopper': SimpleNamespace(**{
        'ENV_NAME': "Hopper-v4",
        'OBS_DIM': 11,
        'ACT_DIM': 3,
        'HIDDEN_DIM': 64,
        'USE_NOISE': True
    }),
    'Pusher': SimpleNamespace(**{
        'ENV_NAME': "Pusher-v5",
        'OBS_DIM': 23,
        'ACT_DIM': 7,
        'HIDDEN_DIM': 128,
        'USE_NOISE': True
    }),
    'Humanoid': SimpleNamespace(**{
        'ENV_NAME': "Humanoid-v4",
        'OBS_DIM': 376,
        'ACT_DIM': 17,
        'HIDDEN_DIM': 512,
        'USE_NOISE': True
    }),
    'Walker2d': SimpleNamespace(**{
        'ENV_NAME': "Walker2d-v4",
        'OBS_DIM': 17,
        'ACT_DIM': 6,
        'HIDDEN_DIM': 64,
        'USE_NOISE': True
    }),
    'Manipulator': SimpleNamespace(**{
        'ENV_NAME': "UR5e-v0",
        'OBS_DIM': 28,
        'ACT_DIM': 6,
        'HIDDEN_DIM': 256,
        'USE_NOISE': True
    }),
    'Reacher3D': SimpleNamespace(**{
        'ENV_NAME': "Reacher-v4",
        'OBS_DIM': 11,
        'ACT_DIM': 2,
        'HIDDEN_DIM': 128,
        'USE_NOISE': True
    }),
    'Quadruped': SimpleNamespace(**{
        'ENV_NAME': "AntMaze-v0",
        'OBS_DIM': 132,
        'ACT_DIM': 12,
        'HIDDEN_DIM': 512,
        'USE_NOISE': True
    }),
    'Bronchoscope': SimpleNamespace(**{
        'ENV_NAME': "Bronchoscope-v0",
        'OBS_DIM': 45,
        'ACT_DIM': 3,
        'HIDDEN_DIM': 256,
        'USE_NOISE': True
    }),
    'HumanoidStandup': SimpleNamespace(**{
        'ENV_NAME': "HumanoidStandup-v4",
        'OBS_DIM': 376,
        'ACT_DIM': 17,
        'HIDDEN_DIM': 512,
        'USE_NOISE': True
    })
}

current_env_name = 'Swimmer'

# Training parameters
TRAIN_CONFIG = dict()
TRAIN_CONFIG['GAMMA'] = 0.99
TRAIN_CONFIG['BATCH_SIZE'] = 256
TRAIN_CONFIG['LEARNING_RATE'] = 2.5e-4
TRAIN_CONFIG['ALPHA'] = 0.2
TRAIN_CONFIG['TAU'] = 0.005

# Model and environment config
MODEL_CONFIG = dict()
MODEL_CONFIG['NUM_ENVS'] = 32
MODEL_CONFIG['NUM_STEPS'] = 1000
MODEL_CONFIG['OBS_SPACE'] = (8,)
MODEL_CONFIG['ACTION_SHAPE'] = Box(-1.0, 1.0, (6,), np.float32)
MODEL_CONFIG['DEVICE'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
MODEL_CONFIG['MAX_ACTION'] = 1.0


class MujocoNormalQNet(AlgoBaseNet):
    """策略网络 + 双 Q 网络 + 目标 Q；用于连续动作熵正则化 RL。"""

    def __init__(self):
        super(MujocoNormalQNet, self).__init__()

        obs_dim = TRAIN_ENVS[current_env_name].OBS_DIM
        act_dim = TRAIN_ENVS[current_env_name].ACT_DIM
        hide_dim = TRAIN_ENVS[current_env_name].HIDDEN_DIM

        if TRAIN_ENVS[current_env_name].USE_NOISE:
            self.alpha_noisy_layers = [
                NoisyLinear(hide_dim, hide_dim),
                NoisyLinear(hide_dim, act_dim),
            ]
            self.beta_noisy_layers = [
                NoisyLinear(hide_dim, hide_dim),
                NoisyLinear(hide_dim, act_dim),
            ]

            self.mu = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                self.alpha_noisy_layers[0],
                nn.ReLU(),
                self.alpha_noisy_layers[1]
            )

            self.log_std = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                self.beta_noisy_layers[0],
                nn.ReLU(),
                self.beta_noisy_layers[1],
            )
        else:
            self.mu = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, act_dim))
            )

            self.log_std = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, act_dim)),
            )

        self.q1_value = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, 1)),
        )

        self.q2_value = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, 1))
        )
        self.configure_optimizer(TRAIN_CONFIG['LEARNING_RATE'])

    def get_distributions(self, states):
        mus = self.mu(states)
        log_stds = self.log_std(states).clamp(-20, 2)
        dists = Normal(mus, torch.exp(log_stds))
        return dists

    def forward(self, states):
        mus = self.mu(states)
        return torch.tanh(mus)

    def get_sample_data(self, states):
        actions, _ = self.sample_action_and_log_prob(states)
        return actions

    def sample_action_and_log_prob(self, states):
        """Reparameterized squashed action and tanh-corrected joint log-prob."""
        dists = self.get_distributions(states)
        raw_actions = dists.rsample()
        actions = torch.tanh(raw_actions)
        log_probs = dists.log_prob(raw_actions)
        log_probs = log_probs - torch.log(1.0 - actions.pow(2) + 1e-6)
        return actions, log_probs.sum(dim=-1, keepdim=True)

    def get_check_data(self, states):
        dists = self.get_distributions(states)
        mus = self.mu(states)
        return torch.tanh(mus), dists.entropy()

    def get_calculate_data(self, states, actions):
        values = self.q1_value(torch.cat((states, actions), -1))
        dists = self.get_distributions(states)
        log_probs = dists.log_prob(actions)
        return values, log_probs, dists.entropy()

    def update_state(self, version, grads_buffer):
        self.apply_gradients(grads_buffer)

        if TRAIN_ENVS[current_env_name].USE_NOISE:
            for noise_layer in self.alpha_noisy_layers:
                noise_layer.sample_noise()
            for noise_layer in self.beta_noisy_layers:
                noise_layer.sample_noise()

    def get_q_values(self, states, actions):
        q_input = torch.cat((states, actions), -1)
        q1_values = self.q1_value(q_input)
        q2_values = self.q2_value(q_input)
        return q1_values, q2_values

    def get_mu_q_values(self, states):
        mus = self.mu(states)
        noise = torch.randn_like(mus)
        mu_actions = mus + torch.exp(self.log_std(states)) * noise
        q_input = torch.cat((states, mu_actions), -1)
        mu_q_values = self.q1_value(q_input)
        return mu_q_values


class MujocoNormalQAgent(AlgoBaseAgent):
    """SAC 采样智能体：从策略网络采样动作并写经验。"""

    def __init__(self, sample_net: MujocoNormalQNet, is_checker):
        super(MujocoNormalQAgent, self).__init__()
        self.model_config = MODEL_CONFIG
        self.sample_net = sample_net
        self.device = next(sample_net.parameters()).device
        self.num_steps = MODEL_CONFIG['NUM_STEPS']
        self.num_envs = MODEL_CONFIG['NUM_ENVS']

        env_name = TRAIN_ENVS[current_env_name].ENV_NAME

        if not is_checker:
            self.envs = [gym.make(env_name) for _ in range(self.num_envs)]
            self.states = [self.envs[i].reset()[0] for i in range(self.num_envs)]
        else:
            print("MujocoNormalQ check mujoco env is", env_name)
            self.envs = gym.make(env_name)
            self.states = self.envs.reset()[0]

    def sample_multi_envs(self, model_dict):
        exps = [[] for _ in range(self.num_envs)]

        for _ in range(self.num_steps):
            actions = self._get_sample_actions(self.states)
            for i in range(self.num_envs):
                next_state_n, reward_n, terminated, truncated, _ = self.envs[i].step(actions[i])
                exps[i].append(Transition(
                    state=self.states[i],
                    action=actions[i],
                    reward=reward_n,
                    terminated=terminated,
                    truncated=truncated,
                    next_state=next_state_n,
                    model_version=model_dict['TRAIN_VERSION'],
                ))
                self.states[i] = (
                    self.envs[i].reset()[0]
                    if terminated or truncated
                    else next_state_n
                )

        return exps

    def check_single_env(self):
        step_record_dict = dict()

        is_done = False
        steps = 0
        mus = []
        rewards = []
        entropys = []

        while True:
            mu, entropy = self._get_single_action(self.states)
            next_state_n, reward_n, is_done, truncated, _ = self.envs.step(mu)
            if is_done or truncated:
                next_state_n = self.envs.reset()[0]
            self.states = next_state_n
            rewards.append(reward_n)
            mus.append(mu)
            entropys.append(entropy)

            steps += 1
            if is_done or truncated:
                break

        step_record_dict['sum_rewards'] = np.sum(rewards)
        step_record_dict['sum_entropys'] = np.sum(entropys)
        step_record_dict['average_mus'] = np.mean(mus)

        return step_record_dict

    @torch.no_grad()
    def _get_sample_actions(self, states):
        states_v = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = self.sample_net.get_sample_data(states_v)
        return actions.cpu().numpy()

    @torch.no_grad()
    def _get_single_action(self, state):
        state_v = torch.as_tensor(np.array(state), dtype=torch.float32, device=self.device)
        mu, entropy = self.sample_net.get_check_data(state_v)
        return mu.cpu().numpy(), entropy.cpu().numpy()


# Replay buffer config
MAX_BUFFER_SIZE = 100000
REPEAT_TIME = 1


def compute_sac_target(
    rewards,
    dones,
    next_q,
    gamma,
    next_log_prob=None,
    alpha=0.0,
):
    """Compute a terminal-aware one-step SAC target."""
    not_done = (~dones).to(dtype=next_q.dtype).unsqueeze(1)
    entropy_adjusted_q = next_q
    if next_log_prob is not None:
        entropy_adjusted_q = next_q - alpha * next_log_prob
    return rewards.unsqueeze(1) + gamma * not_done * entropy_adjusted_q


class MujocoNormalQCalculate(AlgoBaseCalculate):
    """SAC 软贝尔曼目标与策略/α 损失，输出聚合梯度。"""

    def __init__(self, SHARE_MODEL: MujocoNormalQNet):
        super(MujocoNormalQCalculate, self).__init__()
        self.train_config = TRAIN_CONFIG
        self.model_config = MODEL_CONFIG
        self.share_model = SHARE_MODEL
        self.device = next(SHARE_MODEL.parameters()).device
        self.calculate_net = MujocoNormalQNet()
        self.target_net = MujocoNormalQNet().to(self.device)
        self._target_initialized = False

        self.batch_size = TRAIN_CONFIG['BATCH_SIZE']
        self.exps_buffer = ExperienceBuffer(capacity=MAX_BUFFER_SIZE)

    def generate_grads(self, samples, model_dict):

        gamma = self.train_config['GAMMA']

        if not all(isinstance(sample, Transition) for sample in samples):
            raise TypeError("SAC samples must be rl_server.core.messages.Transition instances")

        for sample in samples:
            self.exps_buffer.append(Experience(
                sample.state,
                sample.action,
                sample.reward,
                sample.bootstrap_terminal,
                sample.next_state,
            ))

        if len(self.exps_buffer) < self.batch_size:
            raise ValueError("exps is not Enough")

        self.calculate_net.load_state_dict(self.share_model.state_dict())
        self.calculate_net.to(self.device)
        if not self._target_initialized:
            self.target_net.load_state_dict(self.calculate_net.state_dict())
            self._target_initialized = True
        train_version = model_dict['TRAIN_VERSION']

        self.calculate_net.zero_grad()

        for _ in range(REPEAT_TIME):
            states, actions, rewards, dones, next_states = self.exps_buffer.sample(self.batch_size)

            t_states = torch.Tensor(states).to(self.device)
            t_actions = torch.Tensor(actions).to(self.device)
            t_rewards = torch.Tensor(rewards).to(self.device)
            t_next_states = torch.Tensor(next_states).to(self.device)
            t_dones = torch.as_tensor(dones, dtype=torch.bool, device=self.device)

            # Q loss
            q1_values, q2_values = self.calculate_net.get_q_values(t_states, t_actions)

            with torch.no_grad():
                next_actions, next_log_prob = self.target_net.sample_action_and_log_prob(
                    t_next_states
                )
                next_q1, next_q2 = self.target_net.get_q_values(t_next_states, next_actions)
                next_q = torch.min(next_q1, next_q2)
                target_q = compute_sac_target(
                    t_rewards,
                    t_dones,
                    next_q,
                    gamma,
                    next_log_prob,
                    self.train_config['ALPHA'],
                )

            q_loss = (F.mse_loss(q1_values, target_q) + F.mse_loss(q2_values, target_q)) / REPEAT_TIME
            q_loss.backward()

            q_parameters = [
                *self.calculate_net.q1_value.parameters(),
                *self.calculate_net.q2_value.parameters(),
            ]
            for parameter in q_parameters:
                parameter.requires_grad_(False)
            policy_actions, log_prob = self.calculate_net.sample_action_and_log_prob(
                t_states
            )
            policy_q1, policy_q2 = self.calculate_net.get_q_values(
                t_states, policy_actions
            )
            actor_loss = (
                self.train_config['ALPHA'] * log_prob
                - torch.min(policy_q1, policy_q2)
            ).mean() / REPEAT_TIME
            actor_loss.backward()
            for parameter in q_parameters:
                parameter.requires_grad_(True)

        grads = [
            param.grad.data.cpu().numpy()
            if param.grad is not None else None
            for param in self.calculate_net.parameters()
        ]

        tau = self.train_config['TAU']
        with torch.no_grad():
            for target, source in zip(
                self.target_net.parameters(), self.calculate_net.parameters()
            ):
                target.data.lerp_(source.data, tau)

        return [grads], train_version
