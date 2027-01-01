# -*- coding: utf-8 -*-
"""DQN 梯度计算器：经验回放缓冲、目标网络与 MSE TD 损失。
"""
import numpy as np
import torch
import torch.nn.functional as F

from rl_server.core.optim import default_device, trainable_parameters, validate_finite_gradients
from rl_server.core.base import AlgoBaseCalculate
from rl_server.core.buffers import Experience, ExperienceBuffer
from rl_server.core.ppo_utils import parse_dqn_samples
from rl_server.algorithms.dqn.network import (
    DQNGymClassicNet, TRAIN_CONFIG, MODEL_CONFIG, MAX_BUFFER_SIZE
)


class DQNGymClassicCalculate(AlgoBaseCalculate):
    """维护在线网、目标网与经验池，从样本生成一步聚合梯度。"""

    def __init__(self, SHARE_MODEL: DQNGymClassicNet):
        super(DQNGymClassicCalculate, self).__init__()
        self.train_config = TRAIN_CONFIG
        self.model_config = MODEL_CONFIG
        self.share_model = SHARE_MODEL
        self.device = default_device(SHARE_MODEL)
        self.calculate_net = DQNGymClassicNet().to(self.device)
        self.target_net = DQNGymClassicNet().to(self.device)
        self.target_net.load_state_dict(SHARE_MODEL.state_dict())
        self.exps_buffer = ExperienceBuffer(capacity=MAX_BUFFER_SIZE)

        self.gamma = self.train_config.GAMMA
        self.batch_size = TRAIN_CONFIG.BATCH_SIZE
        self.version_diff = 10
        self.num_repeat = 64
        self.update_version = 0

    def generate_grads(self, samples, model_dict):
        """将样本写入经验池，采样若干 minibatch 重复反传，返回 ``[grads]`` 与当前训练版本。"""
        parsed = parse_dqn_samples(samples)
        for i in range(len(parsed["states"])):
            if not parsed["has_next"][i]:
                continue
            exp = Experience(
                parsed["states"][i], parsed["actions"][i], parsed["rewards"][i],
                bool(parsed["done"][i]), parsed["next_states"][i],
                bool(parsed["terminated"][i]), bool(parsed["truncated"][i]),
            )
            self.exps_buffer.append(exp)

        if len(self.exps_buffer) < self.batch_size:
            raise ValueError("exps is not Enough")

        train_version = int(model_dict['TRAIN_VERSION'])
        self.calculate_net.load_state_dict(self.share_model.state_dict())
        # Target sync is a function of committed global version, not a local
        # per-trainer batch counter.
        if train_version % self.version_diff == 0:
            self.target_net.load_state_dict(self.calculate_net.state_dict())

        self.calculate_net.zero_grad()

        for _ in range(self.num_repeat):
            (s_states, s_actions, s_rewards, s_dones, s_next_states,
             s_terminated, s_truncated) = self.exps_buffer.sample_transitions(self.batch_size)

            states_v = torch.as_tensor(s_states, dtype=torch.float32, device=self.device)
            actions_v = torch.as_tensor(s_actions, dtype=torch.long, device=self.device)
            rewards_v = torch.as_tensor(s_rewards, dtype=torch.float32, device=self.device)
            next_states_v = torch.as_tensor(s_next_states, dtype=torch.float32, device=self.device)
            terminated_v = torch.as_tensor(s_terminated, dtype=torch.bool, device=self.device)

            q_values: torch.Tensor = self.calculate_net.get_q_values(states_v)
            q_values = q_values.gather(1, actions_v.unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                next_q_values: torch.Tensor = self.calculate_net.get_q_values(next_states_v)
                expected_actions = torch.max(next_q_values, 1)[1]
                target_next_q_values: torch.Tensor = self.target_net.get_q_values(next_states_v)
                target_next_q_values = target_next_q_values.gather(1, expected_actions.unsqueeze(1)).squeeze(1)
                # Only true termination stops bootstrap; truncation bootstraps
                # from the explicit final observation stored in next_states.
                target_next_q_values[terminated_v] = 0.0
                expected_q_values = rewards_v + self.gamma * target_next_q_values

            loss = F.mse_loss(q_values, expected_q_values) / self.num_repeat
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("DQN loss is non-finite")
            loss.backward()

        grads = [
            param.grad.data.cpu().numpy()
            if param.grad is not None else None
            for param in trainable_parameters(self.calculate_net)
        ]
        validate_finite_gradients(grads, "dqn")
        self.update_version = self.update_version + 1

        # 算法侧指标：没有 loss 的日志无法判断"在学"还是"空转"。
        model_dict['trainer_metrics'] = {
            'q_loss': float(loss.item()),
            'buffer_size': float(len(self.exps_buffer)),
        }

        return [grads], model_dict['TRAIN_VERSION']
