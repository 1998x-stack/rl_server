# -*- coding: utf-8 -*-
"""TD3 for continuous-control Gymnasium environments."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.spaces import Box

from rl_server.core.base import AlgoBaseAgent, AlgoBaseCalculate, AlgoBaseNet, layer_init
from rl_server.core.buffers import Experience, ExperienceBuffer
from rl_server.core.messages import Transition


def _env(name, obs, act, hidden):
    return SimpleNamespace(ENV_NAME=name, OBS_DIM=obs, ACT_DIM=act, HIDDEN_DIM=hidden)


TRAIN_ENVS = {
    'Swimmer': _env('Swimmer-v4', 8, 2, 64),
    'HalfCheetah': _env('HalfCheetah-v4', 17, 6, 256),
    'Ant': _env('Ant-v4', 27, 8, 256),
    'Hopper': _env('Hopper-v4', 11, 3, 256),
    'Pusher': _env('Pusher-v5', 23, 7, 256),
    'Humanoid': _env('Humanoid-v4', 376, 17, 512),
    'Walker2d': _env('Walker2d-v4', 17, 6, 256),
    'Manipulator': _env('UR5e-v0', 28, 6, 256),
    'Reacher3D': _env('Reacher-v4', 11, 2, 128),
    'Quadruped': _env('AntMaze-v0', 132, 12, 512),
    'Bronchoscope': _env('Bronchoscope-v0', 45, 3, 256),
    'HumanoidStandup': _env('HumanoidStandup-v4', 376, 17, 512),
}

current_env_name = 'Swimmer'

TRAIN_CONFIG = {
    'GAMMA': 0.99,
    'BATCH_SIZE': 256,
    'LEARNING_RATE': 3e-4,
    'TAU': 0.005,
    'POLICY_NOISE': 0.2,
    'NOISE_CLIP': 0.5,
    'POLICY_DELAY': 2,
    'EXPLORATION_NOISE': 0.1,
}

MODEL_CONFIG = {
    'NUM_ENVS': 32,
    'NUM_STEPS': 1000,
    'OBS_SPACE': (8,),
    'ACTION_SHAPE': Box(-1.0, 1.0, (2,), np.float32),
    'DEVICE': torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
    'MAX_ACTION': 1.0,
}

MAX_BUFFER_SIZE = 100000


def _mlp(input_dim, hidden_dim, output_dim, final_activation=None):
    layers = [
        layer_init(nn.Linear(input_dim, hidden_dim)),
        nn.ReLU(),
        layer_init(nn.Linear(hidden_dim, hidden_dim)),
        nn.ReLU(),
        layer_init(nn.Linear(hidden_dim, output_dim), std=0.01),
    ]
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class MujocoNormalQNet(AlgoBaseNet):
    """Deterministic actor with independent twin Q critics."""

    def __init__(self):
        super().__init__()
        environment = TRAIN_ENVS[current_env_name]
        self.max_action = MODEL_CONFIG['MAX_ACTION']
        self.actor = _mlp(
            environment.OBS_DIM,
            environment.HIDDEN_DIM,
            environment.ACT_DIM,
            nn.Tanh(),
        )
        critic_input = environment.OBS_DIM + environment.ACT_DIM
        self.q1 = _mlp(critic_input, environment.HIDDEN_DIM, 1)
        self.q2 = _mlp(critic_input, environment.HIDDEN_DIM, 1)
        self.configure_optimizer(TRAIN_CONFIG['LEARNING_RATE'])

    def forward(self, states):
        return self.actor(states) * self.max_action

    def get_sample_data(self, states):
        """Compatibility method returning deterministic actions and zero log-probs."""
        actions = self(states)
        return actions, torch.zeros_like(actions)

    def get_check_data(self, states):
        actions = self(states)
        return actions, torch.zeros_like(actions)

    def get_q_values(self, states, actions):
        inputs = torch.cat((states, actions), dim=-1)
        return self.q1(inputs), self.q2(inputs)

    def get_mu_q_values(self, states):
        actions = self(states)
        return self.q1(torch.cat((states, actions), dim=-1))

    def update_state(self, version, grads_buffer):
        parameters = list(self.parameters())
        if len(parameters) != len(grads_buffer):
            raise ValueError(
                f'Gradient count mismatch: expected {len(parameters)}, got {len(grads_buffer)}'
            )
        self._optimizer.zero_grad()
        actor_ids = {id(parameter) for parameter in self.actor.parameters()}
        update_actor = version % TRAIN_CONFIG['POLICY_DELAY'] == 0
        for index, (parameter, gradient) in enumerate(zip(parameters, grads_buffer)):
            if gradient is None:
                raise ValueError(f'Gradient {index} is None')
            tensor = torch.as_tensor(
                gradient, dtype=parameter.dtype, device=parameter.device
            )
            if tensor.shape != parameter.shape:
                raise ValueError(f'Gradient {index} shape mismatch')
            if update_actor or id(parameter) not in actor_ids:
                parameter.grad = tensor
        self._optimizer.step()


class MujocoNormalQAgent(AlgoBaseAgent):
    """Collect deterministic-policy transitions with Gaussian exploration."""

    def __init__(self, sample_net: MujocoNormalQNet, is_checker=False):
        super().__init__()
        self.sample_net = sample_net
        self.device = next(sample_net.parameters()).device
        self.num_steps = MODEL_CONFIG['NUM_STEPS']
        self.num_envs = MODEL_CONFIG['NUM_ENVS']
        env_name = TRAIN_ENVS[current_env_name].ENV_NAME
        if is_checker:
            self.envs = gym.make(env_name)
            self.states = self.envs.reset()[0]
        else:
            self.envs = [gym.make(env_name) for _ in range(self.num_envs)]
            self.states = [environment.reset()[0] for environment in self.envs]

    def sample_multi_envs(self, model_dict):
        trajectories = [[] for _ in range(self.num_envs)]
        for _ in range(self.num_steps):
            actions = self._actions(self.states, explore=True)
            for index, environment in enumerate(self.envs):
                next_state, reward, terminated, truncated, _ = environment.step(
                    actions[index]
                )
                trajectories[index].append(Transition(
                    state=self.states[index],
                    action=actions[index],
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    next_state=next_state,
                    model_version=model_dict['TRAIN_VERSION'],
                ))
                self.states[index] = (
                    environment.reset()[0]
                    if terminated or truncated
                    else next_state
                )
        return trajectories

    def check_single_env(self):
        rewards = []
        actions = []
        while True:
            action = self._actions([self.states], explore=False)[0]
            next_state, reward, terminated, truncated, _ = self.envs.step(action)
            rewards.append(reward)
            actions.append(action)
            self.states = next_state
            if terminated or truncated:
                self.states = self.envs.reset()[0]
                break
        return {'sum_rewards': np.sum(rewards), 'average_mus': np.mean(actions)}

    @torch.no_grad()
    def _actions(self, states, explore):
        tensor = torch.as_tensor(
            np.asarray(states), dtype=torch.float32, device=self.device
        )
        actions = self.sample_net(tensor)
        if explore:
            actions = actions + torch.randn_like(actions) * TRAIN_CONFIG['EXPLORATION_NOISE']
        return actions.clamp(-self.sample_net.max_action, self.sample_net.max_action).cpu().numpy()


class MujocoNormalQCalculate(AlgoBaseCalculate):
    """Replay-buffer TD3 learner with twin targets and policy smoothing."""

    def __init__(self, share_model: MujocoNormalQNet):
        super().__init__()
        self.share_model = share_model
        self.device = next(share_model.parameters()).device
        self.calculate_net = MujocoNormalQNet().to(self.device)
        self.target_net = MujocoNormalQNet().to(self.device)
        self.buffer = ExperienceBuffer(MAX_BUFFER_SIZE)
        self.batch_size = TRAIN_CONFIG['BATCH_SIZE']
        self._target_initialized = False

    def generate_grads(self, samples, model_dict):
        if not all(isinstance(sample, Transition) for sample in samples):
            raise TypeError('TD3 samples must be Transition instances')
        for sample in samples:
            self.buffer.append(Experience(
                sample.state,
                sample.action,
                sample.reward,
                sample.bootstrap_terminal,
                sample.next_state,
            ))
        if len(self.buffer) < self.batch_size:
            raise ValueError('exps is not Enough')

        self.calculate_net.load_state_dict(self.share_model.state_dict())
        if not self._target_initialized:
            self.target_net.load_state_dict(self.calculate_net.state_dict())
            self._target_initialized = True

        states, actions, rewards, dones, next_states = self.buffer.sample(
            self.batch_size
        )
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
        next_states = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )

        self.calculate_net.zero_grad()
        with torch.no_grad():
            noise = torch.randn_like(actions) * TRAIN_CONFIG['POLICY_NOISE']
            noise = noise.clamp(-TRAIN_CONFIG['NOISE_CLIP'], TRAIN_CONFIG['NOISE_CLIP'])
            next_actions = (self.target_net(next_states) + noise).clamp(
                -self.target_net.max_action, self.target_net.max_action
            )
            target_q1, target_q2 = self.target_net.get_q_values(
                next_states, next_actions
            )
            not_done = (~dones).float().unsqueeze(1)
            target = rewards.unsqueeze(1) + TRAIN_CONFIG['GAMMA'] * not_done * torch.min(
                target_q1, target_q2
            )

        q1, q2 = self.calculate_net.get_q_values(states, actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        critic_loss.backward()

        critic_parameters = [
            *self.calculate_net.q1.parameters(),
            *self.calculate_net.q2.parameters(),
        ]
        for parameter in critic_parameters:
            parameter.requires_grad_(False)
        actor_loss = -self.calculate_net.get_mu_q_values(states).mean()
        actor_loss.backward()
        for parameter in critic_parameters:
            parameter.requires_grad_(True)

        gradients = [
            parameter.grad.detach().cpu().numpy()
            if parameter.grad is not None else None
            for parameter in self.calculate_net.parameters()
        ]

        tau = TRAIN_CONFIG['TAU']
        with torch.no_grad():
            for target_parameter, source_parameter in zip(
                self.target_net.parameters(), self.calculate_net.parameters()
            ):
                target_parameter.data.lerp_(source_parameter.data, tau)
        return [gradients], model_dict['TRAIN_VERSION']
