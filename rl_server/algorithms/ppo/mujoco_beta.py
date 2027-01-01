# -*- coding: utf-8 -*-
"""MuJoCo 连续控制上的 PPO：Beta 分布策略（有界动作）与价值网络。
"""
import os

import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np
from gymnasium.spaces.box import Box
from torch.nn import functional as F
from torch.distributions.beta import Beta
from types import SimpleNamespace

from rl_server.core.base import AlgoBaseNet, AlgoBaseAgent, AlgoBaseCalculate, layer_init
from rl_server.core.optim import assign_gradients, get_cached_adam, trainable_parameters, validate_finite_gradients
from rl_server.core.ppo_utils import compute_gae_tensors, parse_transition_samples, safe_log_ratio
from rl_server.core.noisy import NoisyLinear, GradCoef

ALGORITHM_REVISION = "ppo-beta-v2"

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

# Training parameters
TRAIN_CONFIG = dict()
TRAIN_CONFIG['GAE_LAMBDA'] = 0.95
TRAIN_CONFIG['GAMMA'] = 0.99
TRAIN_CONFIG['CLIP_COEF'] = 0.2
TRAIN_CONFIG['MAX_CLIP_COEF'] = 100
TRAIN_CONFIG['ENT_COEF'] = 0.2
TRAIN_CONFIG['VLAUE_COEF'] = 2
TRAIN_CONFIG['IS_CLIP_VALUE_LOSS'] = False
TRAIN_CONFIG['LEARNING_RATE'] = 2.5e-4
TRAIN_CONFIG['RATIO_COEF'] = 1
# Ablation: which ratio/pg_loss variant to use for final policy gradient
# 'mixed' (default), 'discrete', 'prod', 'avg_discrete_prod'
TRAIN_CONFIG['PPO_LOSS_TYPE'] = 'prod'

# Model and environment config
MODEL_CONFIG = dict()
MODEL_CONFIG['NUM_ENVS'] = 32
MODEL_CONFIG['NUM_STEPS'] = 1000
MODEL_CONFIG['OBS_SPACE'] = (TRAIN_ENVS[current_env_name].OBS_DIM,)
MODEL_CONFIG['ACTION_SHAPE'] = Box(-1.0, 1.0, (TRAIN_ENVS[current_env_name].ACT_DIM,), np.float32)
MODEL_CONFIG['DEVICE'] = torch.device('cpu')
MODEL_CONFIG['MAX_ACTION'] = 1.0


class MujocoBetaNet(AlgoBaseNet):
    """Beta 分布参数化策略与价值头；动作为 [0,1] 再线性映射到环境区间。"""

    def __init__(self):
        super(MujocoBetaNet, self).__init__()

        obs_dim = TRAIN_ENVS[current_env_name].OBS_DIM
        act_dim = TRAIN_ENVS[current_env_name].ACT_DIM
        hide_dim = TRAIN_ENVS[current_env_name].HIDDEN_DIM

        if TRAIN_ENVS[current_env_name].USE_NOISE:
            self.alpha_noisy_layers = [NoisyLinear(hide_dim, act_dim), NoisyLinear(hide_dim, hide_dim)]
            self.beta_noisy_layers = [NoisyLinear(hide_dim, act_dim), NoisyLinear(hide_dim, hide_dim)]

            self.alpha = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                self.alpha_noisy_layers[1],
                nn.ReLU(),
                self.alpha_noisy_layers[0],
                nn.Softplus()
            )

            self.beta = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                self.beta_noisy_layers[1],
                nn.ReLU(),
                self.beta_noisy_layers[0],
                nn.Softplus()
            )
        else:
            self.alpha = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, act_dim)),
                nn.Softplus()
            )

            self.beta = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, hide_dim)),
                nn.ReLU(),
                layer_init(nn.Linear(hide_dim, act_dim)),
                nn.Softplus()
            )

        self.value = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, hide_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hide_dim, 1))
        )

    def get_distributions(self, states):
        alphas = self.alpha(states) + 1.0
        betas = self.beta(states) + 1.0
        dists = Beta(alphas, betas)
        return dists

    def forward(self, states):
        dists = self.get_distributions(states)
        mus = (dists.mean - 0.5) * 2.0 * MODEL_CONFIG['MAX_ACTION']
        return mus

    def get_sample_data(self, states):
        dists = self.get_distributions(states)
        sample_actions = dists.sample()
        log_probs = dists.log_prob(sample_actions)
        actions = (sample_actions - 0.5) * 2.0 * MODEL_CONFIG['MAX_ACTION']
        return sample_actions, actions, log_probs

    def get_check_data(self, states):
        dists = self.get_distributions(states)
        mus = (dists.mean - 0.5) * 2.0 * MODEL_CONFIG['MAX_ACTION']
        log_probs = dists.log_prob(dists.mean)
        return mus, dists.entropy(), log_probs

    def get_calculate_data(self, states, actions):
        values = self.value(states)
        dists = self.get_distributions(states)
        log_probs = dists.log_prob(actions)
        return values, log_probs, dists.entropy()

    def update_state(self, version, grads_buffer):
        params = trainable_parameters(self)
        # 复用 Adam：每次新建会丢掉一阶/二阶矩。
        train_optim = get_cached_adam(self, 'main', params, TRAIN_CONFIG['LEARNING_RATE'])
        train_optim.zero_grad()
        assign_gradients(params, grads_buffer)
        train_optim.step()

        if TRAIN_ENVS[current_env_name].USE_NOISE:
            for noise_layer in self.alpha_noisy_layers:
                noise_layer.sample_noise()
            for noise_layer in self.beta_noisy_layers:
                noise_layer.sample_noise()


class MujocoBetaAgent(AlgoBaseAgent):
    """并行环境 rollout 与单环境评估，与 ``MujocoBetaNet`` 配套。"""

    def __init__(self, sample_net: MujocoBetaNet, is_checker):
        super(MujocoBetaAgent, self).__init__()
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
            print("MujocoBeta check mujoco env is", env_name)
            self.envs = gym.make(env_name)
            self.states = self.envs.reset()[0]

    def sample_multi_envs(self, model_dict):
        exps = [[] for _ in range(self.num_envs)]
        version = int(model_dict['TRAIN_VERSION'])
        for _ in range(self.num_steps):
            # 采样中途响应退出请求：否则一次 rollout（MuJoCo 数秒、MicroRTS 更久）
            # 期间 worker 无法退出，只能等满 grace 后被 terminate（env/JVM 清理全丢）。
            if model_dict.get('is_exit'):
                return None
            sample_acitons, actions, log_probs = self._get_sample_actions(self.states)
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
                    current_obs, sample_acitons[i], reward_n,
                    bool(terminated_n or truncated_n), log_probs[i], version,
                    bool(terminated_n), bool(truncated_n), final_obs, version,
                ])

        return exps

    def check_single_env(self):
        step_record_dict = dict()

        is_done = False
        steps = 0
        mus = []
        rewards = []
        entropys = []
        log_probs = []

        while True:
            # 评估中途让出：否则一次回合要跑满（MuJoCo 数秒、MicroRTS 更久），
            # worker 只能被 SIGTERM 强杀，env/JVM 与 semaphore 都来不及清理。
            if self._stop_requested():
                return None
            mu, entropy, log_prob = self._get_single_action(self.states)
            next_state_n, reward_n, is_done, truncated, _ = self.envs.step(mu)
            if is_done or truncated:
                next_state_n = self.envs.reset()[0]
            self.states = next_state_n
            rewards.append(reward_n)
            mus.append(mu)
            entropys.append(entropy)
            log_probs.append(log_prob)

            steps += 1
            if is_done or truncated:
                break

        step_record_dict['sum_rewards'] = np.sum(rewards)
        step_record_dict['mean_entropys'] = np.mean(entropys)
        step_record_dict['mean_mus'] = np.mean(mus)
        step_record_dict['mean_log_probs'] = np.mean(log_probs)

        return step_record_dict

    @torch.no_grad()
    def _get_sample_actions(self, states):
        states_v = torch.as_tensor(np.array(states), dtype=torch.float32,
                                   device=self._net_device())
        sample_acitons, actions, log_probs = self.sample_net.get_sample_data(states_v)
        return sample_acitons.cpu().numpy(), actions.cpu().numpy(), log_probs.cpu().numpy()

    @torch.no_grad()
    def _get_single_action(self, state):
        state_v = torch.as_tensor(np.array(state), dtype=torch.float32,
                                  device=self._net_device())
        mu, entropy, log_prob = self.sample_net.get_check_data(state_v)
        return mu.cpu().numpy(), entropy.cpu().numpy(), log_prob.cpu().numpy()


class MujocoBetaCalculate(AlgoBaseCalculate):
    """PPO 目标下从样本轨迹计算策略/价值梯度。"""

    def __init__(self, SHARE_MODEL: MujocoBetaNet):
        super(MujocoBetaCalculate, self).__init__()
        self.train_config = TRAIN_CONFIG
        self.model_config = MODEL_CONFIG
        self.share_model = SHARE_MODEL
        self.device = self.model_config['DEVICE']
        self.calculate_net = MujocoBetaNet()
        self.calculate_net.to(self.device)

    def generate_grads(self, samples, model_dict):

        train_version = model_dict['TRAIN_VERSION']
        gamma = self.train_config['GAMMA']
        gae_lambda = self.train_config['GAE_LAMBDA']
        vf_coef = self.train_config['VLAUE_COEF']
        ent_coef = self.train_config['ENT_COEF']
        ratio_coef = TRAIN_CONFIG['RATIO_COEF']

        parsed = parse_transition_samples(samples)
        t_states = torch.as_tensor(parsed["states"], dtype=torch.float32, device=self.device)
        t_actions = torch.as_tensor(parsed["actions"], dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(parsed["log_probs"], dtype=torch.float32,
                                        device=self.device)

        self.calculate_net.to(self.device)
        self.calculate_net.load_state_dict(self.share_model.state_dict())
        t_new_values, t_new_log_probs, t_entropys = self.calculate_net.get_calculate_data(t_states, t_actions)

        with torch.no_grad():
            rewards_t = torch.as_tensor(parsed["rewards"], dtype=torch.float32,
                                        device=self.device)
            terminated_t = torch.as_tensor(parsed["terminated"], dtype=torch.bool,
                                           device=self.device)
            truncated_t = torch.as_tensor(parsed["truncated"], dtype=torch.bool,
                                          device=self.device)
            has_next_t = torch.as_tensor(parsed["has_next"], dtype=torch.bool,
                                         device=self.device)
            next_states_t = torch.as_tensor(parsed["next_states"], dtype=torch.float32,
                                            device=self.device)
            values_t = t_new_values.squeeze(-1)
            next_values_t = self.calculate_net.value(next_states_t).squeeze(-1)
            next_values_t = torch.where(has_next_t, next_values_t,
                                        torch.zeros_like(next_values_t))
            advantages, returns = compute_gae_tensors(
                rewards_t, values_t, next_values_t, terminated_t, truncated_t,
                gamma, gae_lambda,
            )
            t_advantages = advantages.unsqueeze(-1).expand_as(t_new_log_probs)
            t_returns = returns.unsqueeze(-1)

        # discrete ratio (clamped/fail-closed on non-finite log-probs)
        ratio1 = safe_log_ratio(t_new_log_probs, old_log_probs)

        # standard joint-action ratio exp(sum logp_new - sum logp_old)
        joint_ratio = safe_log_ratio(t_new_log_probs.sum(1), old_log_probs.sum(1))
        ratio2 = joint_ratio.reshape(-1, 1).expand_as(ratio1)

        # legacy mixed ablation (non-default)
        ratio3 = (GradCoef.apply(ratio1, ratio_coef) + GradCoef.apply(ratio2, 2.0 - ratio_coef)) / 2

        # --- Ablation: pg_loss variants (controlled by TRAIN_CONFIG['PPO_LOSS_TYPE']) ---
        pg_loss1 = self.get_pg_loss(ratio1, t_advantages)  # discrete
        pg_loss2 = self.get_pg_loss(ratio2, t_advantages)  # prod
        pg_loss3 = self.get_pg_loss(ratio3, t_advantages)  # mixed (default)
        pg_loss4 = (pg_loss1 + pg_loss2) / 2               # avg discrete+prod

        loss_type = self.train_config.get('PPO_LOSS_TYPE', 'prod')
        pg_loss_map = {
            'discrete': pg_loss1,
            'prod': pg_loss2,
            'mixed': pg_loss3,
            'avg_discrete_prod': pg_loss4,
        }
        pg_loss = -torch.mean(pg_loss_map[loss_type])

        v_loss = F.mse_loss(t_returns, t_new_values) * vf_coef

        e_loss = -torch.mean(t_entropys) * ent_coef

        loss = pg_loss + v_loss + e_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("PPO Beta loss is non-finite")

        self.calculate_net.zero_grad()

        loss.backward()

        grads = [
            param.grad.data.cpu().numpy()
            if param.grad is not None else None
            for param in trainable_parameters(self.calculate_net)
        ]
        validate_finite_gradients(grads, "ppo_beta")

        total_norm = 0.0
        for param in self.calculate_net.parameters():
            if param.grad is not None:
                total_norm += float(param.grad.data.norm(2).item()) ** 2
        model_dict['trainer_metrics'] = {
            'policy_loss': float(pg_loss.item()),
            'value_loss': float(v_loss.item()),
            'entropy': float(e_loss.item()),
            'gradient_norm': total_norm ** 0.5,
        }

        return [grads], train_version

    def get_pg_loss(self, ratio, advantage, clip_max=False):

        clip_coef = self.train_config['CLIP_COEF']
        max_clip_coef = self.train_config['MAX_CLIP_COEF']

        positive = torch.where(ratio >= 1.0 + clip_coef, 0 * advantage, advantage)
        if clip_max:
            negtive = torch.where(ratio <= 1.0 - clip_coef, 0 * advantage, torch.where(ratio >= max_clip_coef, 0 * advantage, advantage))
        else:
            negtive = torch.where(ratio <= 1.0 - clip_coef, 0 * advantage, advantage)

        return torch.where(advantage >= 0, positive, negtive) * ratio

    def get_r_coef(self, ratio, advantage, clip_max=False):
        clip_coef = self.train_config['CLIP_COEF']
        max_clip_coef = self.train_config['MAX_CLIP_COEF']

        positive = torch.where(ratio >= 1.0 + clip_coef, 0, 1)
        if clip_max:
            negtive = torch.where(ratio <= 1.0 - clip_coef, 0, torch.where(ratio >= max_clip_coef, 0, 1))
        else:
            negtive = torch.where(ratio <= 1.0 - clip_coef, 0, 1)

        return torch.where(advantage >= 0, positive, negtive)

    def get_prod_ratio(self, ratio):
        act_dim = ratio.shape[1]
        select_ratio = [ratio.select(1, i) for i in range(act_dim)]

        prod_ratio = []

        for i in range(act_dim):
            prod_value = 1
            for j in range(act_dim):
                if i != j:
                    prod_value *= select_ratio[j].detach()
            prod_ratio.append(select_ratio[i] * prod_value)

        return torch.stack(prod_ratio, dim=1)
