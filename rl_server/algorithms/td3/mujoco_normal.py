# -*- coding: utf-8 -*-
"""MuJoCo 连续控制上的 TD3（Twin Delayed DDPG）。

结构：确定性 actor + 双 critic + 对应目标网络；目标策略平滑；延迟 actor
更新；Polyak 同步。算法修订 ``td3-v2``（旧的 PPO/Q 混合实现不再兼容）。
"""
import copy

import os

import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
from gymnasium.spaces.box import Box
from torch.nn import functional as F
from types import SimpleNamespace

from rl_server.core.base import AlgoBaseNet, AlgoBaseAgent, AlgoBaseCalculate, layer_init
from rl_server.core.optim import assign_gradients, get_cached_adam, trainable_parameters, validate_finite_gradients
from rl_server.core.buffers import Experience, ExperienceBuffer
from rl_server.core.ppo_utils import parse_transition_samples

ALGORITHM_REVISION = "td3-v2"

TRAIN_ENVS = {
    'Swimmer': SimpleNamespace(**{
        'ENV_NAME': "Swimmer-v4",
        'OBS_DIM': 8,
        'ACT_DIM': 2,
        'HIDDEN_DIM': 32,
        'USE_NOISE': True
    }),
    'InvertedPendulum': SimpleNamespace(**{
        'ENV_NAME': "InvertedPendulum-v4",
        'OBS_DIM': 4,
        'ACT_DIM': 1,
        'HIDDEN_DIM': 64,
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

def _select_env(default: str) -> str:
    selected = os.environ.get('RL_MUJOCO_ENV', default)
    if selected not in TRAIN_ENVS:
        raise ValueError(
            f"Unknown RL_MUJOCO_ENV={selected!r}; supported={sorted(TRAIN_ENVS)}")
    return selected


current_env_name = _select_env('Swimmer')

# Training parameters (TD3 standard form)
TRAIN_CONFIG = dict()
TRAIN_CONFIG['GAMMA'] = 0.99
TRAIN_CONFIG['TAU'] = 0.005
TRAIN_CONFIG['BATCH_SIZE'] = 256
TRAIN_CONFIG['LEARNING_RATE'] = 2.5e-4
TRAIN_CONFIG['POLICY_DELAY'] = 2
TRAIN_CONFIG['TARGET_NOISE_STD'] = 0.2
TRAIN_CONFIG['TARGET_NOISE_CLIP'] = 0.5
TRAIN_CONFIG['MAX_ACTION'] = 1.0
TRAIN_CONFIG['EXPLORATION_NOISE'] = 0.1
TRAIN_CONFIG['REPEAT_TIME'] = 1
TRAIN_CONFIG['PPO_LOSS_TYPE'] = 'prod'  # kept for config-contract compatibility

# Model and environment config
MODEL_CONFIG = dict()
MODEL_CONFIG['NUM_ENVS'] = 32
MODEL_CONFIG['NUM_STEPS'] = 1000
MODEL_CONFIG['OBS_SPACE'] = (TRAIN_ENVS[current_env_name].OBS_DIM,)
MODEL_CONFIG['ACTION_SHAPE'] = Box(-1.0, 1.0, (TRAIN_ENVS[current_env_name].ACT_DIM,), np.float32)
MODEL_CONFIG['DEVICE'] = torch.device('cpu')
MODEL_CONFIG['MAX_ACTION'] = 1.0

LOG_STD_INVALID = None  # deterministic TD3 has no log_std parameter


class MujocoNormalQNet(AlgoBaseNet):
    """Deterministic actor + twin critics + target networks (TD3)."""

    def __init__(self):
        super(MujocoNormalQNet, self).__init__()

        obs_dim = TRAIN_ENVS[current_env_name].OBS_DIM
        act_dim = TRAIN_ENVS[current_env_name].ACT_DIM
        hide_dim = TRAIN_ENVS[current_env_name].HIDDEN_DIM

        self.mu = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, act_dim), std=0.01),
            nn.Tanh()
        )

        q_input_dim = obs_dim + act_dim
        self.q1_value = nn.Sequential(
            layer_init(nn.Linear(q_input_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, 1)),
        )
        self.q2_value = nn.Sequential(
            layer_init(nn.Linear(q_input_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, 1)),
        )

        self.mu_target = copy.deepcopy(self.mu)
        self.target_q1_value = copy.deepcopy(self.q1_value)
        self.target_q2_value = copy.deepcopy(self.q2_value)
        for target in (self.mu_target, self.target_q1_value, self.target_q2_value):
            for param in target.parameters():
                param.requires_grad_(False)

    @torch.no_grad()
    def sync_targets(self):
        """Copy online actor/critics to their target networks."""
        self.mu_target.load_state_dict(self.mu.state_dict())
        self.target_q1_value.load_state_dict(self.q1_value.state_dict())
        self.target_q2_value.load_state_dict(self.q2_value.state_dict())

    def forward(self, states):
        """Deterministic policy action."""
        return self.mu(states)

    def target_policy_action(self, next_states, noise=None):
        """TD3 target policy smoothing with clipped noise and bounded action."""
        next_actions = self.mu_target(next_states)
        if noise is None:
            noise = torch.randn_like(next_actions) * TRAIN_CONFIG['TARGET_NOISE_STD']
        noise = noise.to(device=next_actions.device, dtype=next_actions.dtype)
        clip = TRAIN_CONFIG['TARGET_NOISE_CLIP']
        max_action = TRAIN_CONFIG['MAX_ACTION']
        noise = noise.clamp(-clip, clip)
        return (next_actions + noise).clamp(-max_action, max_action)

    def get_sample_data(self, states):
        """Rollout action with exploration noise (API-compatible pair return)."""
        actions = self.mu(states)
        if TRAIN_CONFIG['EXPLORATION_NOISE'] > 0:
            actions = actions + torch.randn_like(actions) * TRAIN_CONFIG['EXPLORATION_NOISE']
        actions = actions.clamp(-TRAIN_CONFIG['MAX_ACTION'], TRAIN_CONFIG['MAX_ACTION'])
        return actions, torch.zeros_like(actions)

    def get_check_data(self, states):
        actions = self.mu(states)
        return actions, torch.zeros_like(actions)

    def get_q_values(self, states, actions, next_states=None):
        """Return online Q1 and (optionally) target min-Q for next states."""
        q_input = torch.cat((states, actions), -1)
        q1_values = self.q1_value(q_input)
        if next_states is None:
            return q1_values, self.q2_value(q_input)
        with torch.no_grad():
            next_actions = self.target_policy_action(next_states)
            next_input = torch.cat((next_states, next_actions), -1)
            ref_q_values = torch.min(
                self.target_q1_value(next_input), self.target_q2_value(next_input))
        return q1_values, ref_q_values

    def get_mu_q_values(self, states):
        mus = self.mu(states)
        return self.q1_value(torch.cat((states, mus), -1))

    def update_state(self, version, grads_buffer):
        params = trainable_parameters(self)
        assign_gradients(params, grads_buffer)

        actor_params = list(self.mu.parameters())
        critic_params = list(self.q1_value.parameters()) + list(self.q2_value.parameters())
        critic_optim = get_cached_adam(
            self, 'critic', critic_params, TRAIN_CONFIG['LEARNING_RATE'])
        actor_optim = get_cached_adam(
            self, 'actor', actor_params, TRAIN_CONFIG['LEARNING_RATE'])

        critic_optim.step()
        delay = max(1, int(TRAIN_CONFIG['POLICY_DELAY']))
        actor_due = (int(version) % delay == 0)
        if actor_due:
            actor_optim.step()

        for param in params:
            param.grad = None

        tau = TRAIN_CONFIG['TAU']
        with torch.no_grad():
            for target, online in (
                (self.target_q1_value, self.q1_value),
                (self.target_q2_value, self.q2_value),
            ):
                for target_param, online_param in zip(target.parameters(), online.parameters()):
                    target_param.mul_(1.0 - tau).add_(online_param, alpha=tau)
            if actor_due:
                for target_param, online_param in zip(
                        self.mu_target.parameters(), self.mu.parameters()):
                    target_param.mul_(1.0 - tau).add_(online_param, alpha=tau)


class MujocoNormalQAgent(AlgoBaseAgent):
    """TD3 rollout agent with deterministic policy + exploration noise."""

    def __init__(self, sample_net: MujocoNormalQNet, is_checker):
        super(MujocoNormalQAgent, self).__init__()
        self.model_config = MODEL_CONFIG
        self.sample_net = sample_net
        self.device = MODEL_CONFIG['DEVICE']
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
        version = int(model_dict['TRAIN_VERSION'])
        for _ in range(self.num_steps):
            if model_dict.get('is_exit'):
                return None
            actions, log_probs = self._get_sample_actions(self.states)
            for i in range(self.num_envs):
                current_obs = self.states[i]
                next_obs, reward_n, terminated_n, truncated_n, _ = self.envs[i].step(actions[i])
                final_obs = np.asarray(next_obs).copy()
                if terminated_n or truncated_n:
                    reset_obs = self.envs[i].reset()[0]
                    self.states[i] = np.asarray(reset_obs).copy()
                else:
                    self.states[i] = final_obs.copy()
                exps[i].append([
                    current_obs, actions[i], reward_n,
                    bool(terminated_n or truncated_n), log_probs[i], version,
                    bool(terminated_n), bool(truncated_n), final_obs, version,
                ])
        return exps

    def check_single_env(self):
        step_record_dict = dict()
        is_done = False
        mus = []
        rewards = []
        entropys = []

        while True:
            if self._stop_requested():
                return None
            mu, entropy = self._get_single_action(self.states)
            next_state_n, reward_n, is_done, truncated, _ = self.envs.step(mu)
            rewards.append(reward_n)
            mus.append(mu)
            entropys.append(entropy)
            if is_done or truncated:
                self.states = self.envs.reset()[0]
                break
            self.states = next_state_n

        step_record_dict['sum_rewards'] = np.sum(rewards)
        step_record_dict['sum_entropys'] = np.sum(entropys)
        step_record_dict['average_mus'] = np.mean(mus)
        return step_record_dict

    @torch.no_grad()
    def _get_sample_actions(self, states):
        states_v = torch.as_tensor(np.array(states), dtype=torch.float32,
                                   device=self._net_device())
        actions, log_probs = self.sample_net.get_sample_data(states_v)
        return actions.cpu().numpy(), log_probs.cpu().numpy()

    @torch.no_grad()
    def _get_single_action(self, state):
        state_v = torch.as_tensor(np.array(state), dtype=torch.float32,
                                  device=self._net_device())
        mu, entropy = self.sample_net.get_check_data(state_v)
        return mu.cpu().numpy(), entropy.cpu().numpy()


MAX_BUFFER_SIZE = 100000
Q_REPEAT_TIME = 1


class MujocoNormalQCalculate(AlgoBaseCalculate):
    """TD3 twin-critic and deterministic-actor gradients from replay."""

    def __init__(self, SHARE_MODEL: MujocoNormalQNet):
        super(MujocoNormalQCalculate, self).__init__()
        self.train_config = TRAIN_CONFIG
        self.model_config = MODEL_CONFIG
        self.share_model = SHARE_MODEL
        self.device = self.model_config['DEVICE']
        self.calculate_net = MujocoNormalQNet()
        self.batch_size = TRAIN_CONFIG['BATCH_SIZE']
        self.repeat_time = max(1, int(TRAIN_CONFIG.get('REPEAT_TIME', Q_REPEAT_TIME)))
        self.exps_buffer = ExperienceBuffer(capacity=MAX_BUFFER_SIZE)

    def generate_grads(self, samples, model_dict):
        parsed = parse_transition_samples(samples)
        for i in range(len(parsed["states"])):
            if not parsed["has_next"][i]:
                continue
            self.exps_buffer.append(Experience(
                parsed["states"][i], parsed["actions"][i], parsed["rewards"][i],
                bool(parsed["terminated"][i] or parsed["truncated"][i]),
                parsed["next_states"][i],
                bool(parsed["terminated"][i]), bool(parsed["truncated"][i]),
            ))
        if len(self.exps_buffer) < self.batch_size:
            raise ValueError("exps is not Enough")

        train_version = model_dict['TRAIN_VERSION']
        self.calculate_net.to(self.device)
        self.calculate_net.load_state_dict(self.share_model.state_dict())
        self.calculate_net.zero_grad()

        gamma = self.train_config['GAMMA']
        q_loss_value = 0.0
        actor_loss_value = 0.0
        q1_mean_value = 0.0
        target_q_mean_value = 0.0

        for _ in range(self.repeat_time):
            (states, actions, rewards, dones, next_states,
             terminated, truncated) = self.exps_buffer.sample_transitions(self.batch_size)
            t_states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            t_actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
            t_rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            t_terminated = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)
            t_next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                next_actions = self.calculate_net.target_policy_action(t_next_states)
                next_input = torch.cat((t_next_states, next_actions), -1)
                next_q1 = self.calculate_net.target_q1_value(next_input)
                next_q2 = self.calculate_net.target_q2_value(next_input)
                next_q = torch.min(next_q1, next_q2)
                target_q = (t_rewards.unsqueeze(1)
                            + gamma * (1.0 - t_terminated.unsqueeze(1).float()) * next_q)
                if not bool(torch.isfinite(target_q).all()):
                    raise FloatingPointError("TD3 target_q is non-finite")

            q_input = torch.cat((t_states, t_actions), -1)
            q1 = self.calculate_net.q1_value(q_input)
            q2 = self.calculate_net.q2_value(q_input)
            q_loss = (F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)) / self.repeat_time
            if not bool(torch.isfinite(q_loss).all()):
                raise FloatingPointError("TD3 q_loss is non-finite")
            q_loss.backward()

            critic_params = (list(self.calculate_net.q1_value.parameters())
                             + list(self.calculate_net.q2_value.parameters()))
            for param in critic_params:
                param.requires_grad_(False)
            try:
                pi = self.calculate_net.mu(t_states)
                actor_q = self.calculate_net.q1_value(torch.cat((t_states, pi), -1))
                actor_loss = -actor_q.mean() / self.repeat_time
                if not bool(torch.isfinite(actor_loss).all()):
                    raise FloatingPointError("TD3 actor_loss is non-finite")
                actor_loss.backward()
            finally:
                for param in critic_params:
                    param.requires_grad_(True)

            q_loss_value += float(q_loss.item())
            actor_loss_value += float(actor_loss.item())
            q1_mean_value += float(q1.detach().mean().item())
            target_q_mean_value += float(target_q.mean().item())

        grads = [
            param.grad.data.cpu().numpy()
            if param.grad is not None else None
            for param in trainable_parameters(self.calculate_net)
        ]
        validate_finite_gradients(grads, "td3")
        model_dict['trainer_metrics'] = {
            'q_loss': q_loss_value,
            'actor_loss': actor_loss_value,
            'q1_mean': q1_mean_value,
            'target_q_mean': target_q_mean_value,
        }
        return [grads], train_version
