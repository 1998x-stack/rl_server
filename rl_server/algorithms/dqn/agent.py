# -*- coding: utf-8 -*-
"""经典 Gym 环境的 DQN 智能体：向量环境并行采样与单环境评估。
"""
import gymnasium as gym
import numpy as np
import torch

from rl_server.core.base import AlgoBaseAgent
from rl_server.algorithms.dqn.network import (
    DQNGymClassicNet, TRAIN_ENVS, current_env_name, TRAIN_CONFIG, MODEL_CONFIG
)


class DQNGymClassicAgent(AlgoBaseAgent):
    """ε-贪心探索；支持多环境 rollout 与 checker 单环境评估。"""

    def __init__(self, sample_net: DQNGymClassicNet, is_checker):
        super(DQNGymClassicAgent, self).__init__()

        self.model_config = MODEL_CONFIG
        self.sample_net = sample_net
        self.num_steps = MODEL_CONFIG.NUM_STEPS
        self.num_envs = MODEL_CONFIG.NUM_ENVS
        self.epsilon = TRAIN_CONFIG.epsilon

        self.ACT_DIM = TRAIN_ENVS[current_env_name].ACT_DIM
        env_name = TRAIN_ENVS[current_env_name].ENV_NAME

        if not is_checker:
            self.envs = [gym.make(env_name) for _ in range(self.num_envs)]
            self.states = [self.envs[i].reset()[0] for i in range(self.num_envs)]
        else:
            print("DQNGymClassic check env is", env_name)
            self.envs = gym.make(env_name)
            self.states = self.envs.reset()[0]

    def sample_multi_envs(self, model_dict):
        """并行运行 ``NUM_STEPS`` 步，返回每个子环境一条转移序列（含 ``TRAIN_VERSION``）。"""
        exps = [[] for _ in range(self.num_envs)]
        version = int(model_dict['TRAIN_VERSION'])
        for _ in range(self.num_steps):
            # 采样中途响应退出请求：否则一次 rollout（MuJoCo 数秒、MicroRTS 更久）
            # 期间 worker 无法退出，只能等满 grace 后被 terminate（env/JVM 清理全丢）。
            if model_dict.get('is_exit'):
                return None
            actions = self._get_sample_actions(self.states)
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
                    bool(terminated_n or truncated_n), version,
                    bool(terminated_n), bool(truncated_n), final_obs, version,
                ])

        return exps

    def check_single_env(self):
        """单回合直到 ``done``，返回奖励和与动作相关的统计字典。"""
        actions = []
        rewards = []
        is_done = False
        step_record_dict = dict()

        while True:
            # 评估中途让出：否则一次回合要跑满（MuJoCo 数秒、MicroRTS 更久），
            # worker 只能被 SIGTERM 强杀，env/JVM 与 semaphore 都来不及清理。
            if self._stop_requested():
                return None
            action = self._get_single_action(self.states)
            next_state_n, reward_n, is_done, truncated, _ = self.envs.step(action)
            rewards.append(reward_n)
            actions.append(action)
            if is_done or truncated:
                self.states = self.envs.reset()[0]
                break
            self.states = next_state_n

        step_record_dict['sum_rewards'] = np.sum(rewards)
        step_record_dict['average_mus'] = np.mean(actions)

        return step_record_dict

    @torch.no_grad()
    def _get_sample_actions(self, states):
        """批量状态 -> 每个环境独立 epsilon-greedy 动作（训练探索）。"""
        t_states = torch.as_tensor(np.asarray(states), dtype=torch.float32,
                                   device=self._net_device())
        actions = np.asarray(self.sample_net(t_states).cpu().numpy())
        if self.epsilon > 0:
            explore = np.random.random(size=t_states.shape[0]) < self.epsilon
            if explore.any():
                actions = np.array(actions, copy=True)
                actions[explore] = np.random.choice(self.ACT_DIM, size=int(explore.sum()))
        return actions

    @torch.no_grad()
    def _get_single_action(self, state):
        """单状态贪心动作（标量或向量）。"""
        state_v = torch.as_tensor(np.asarray(state), dtype=torch.float32,
                                  device=self._net_device())
        action = self.sample_net(state_v)
        return action.cpu().numpy()
