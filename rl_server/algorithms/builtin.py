"""Declarative lazy providers for algorithms shipped with rl_server."""
from importlib import import_module

from rl_server.contracts.algorithm import AlgorithmSpec


BUILTIN_ALGORITHMS = {
    'DQNGymClassic': (
        'rl_server.algorithms.dqn.network:DQNGymClassicNet',
        'rl_server.algorithms.dqn.agent:DQNGymClassicAgent',
        'rl_server.algorithms.dqn.calculator:DQNGymClassicCalculate',
    ),
    'DQNAtari': (
        'rl_server.algorithms.dqn.atari:AtariDQNNet',
        'rl_server.algorithms.dqn.atari:AtariDQNAgent',
        'rl_server.algorithms.dqn.atari:AtariDQNCalculate',
    ),
    'MujocoNormal': (
        'rl_server.algorithms.ppo.mujoco_normal:MujocoNormalNet',
        'rl_server.algorithms.ppo.mujoco_normal:MujocoNormalAgent',
        'rl_server.algorithms.ppo.mujoco_normal:MujocoNormalCalculate',
    ),
    'MicroRTS': (
        'rl_server.algorithms.ppo.microrts:MicroRTSNet',
        'rl_server.algorithms.ppo.microrts:MicroRTSAgent',
        'rl_server.algorithms.ppo.microrts:MicroRTSCalculate',
    ),
    'MujocoBeta': (
        'rl_server.algorithms.ppo.mujoco_beta:MujocoBetaNet',
        'rl_server.algorithms.ppo.mujoco_beta:MujocoBetaAgent',
        'rl_server.algorithms.ppo.mujoco_beta:MujocoBetaCalculate',
    ),
    'SACMujocoNormal': (
        'rl_server.algorithms.sac.mujoco_normal:MujocoNormalQNet',
        'rl_server.algorithms.sac.mujoco_normal:MujocoNormalQAgent',
        'rl_server.algorithms.sac.mujoco_normal:MujocoNormalQCalculate',
    ),
    'TD3MujocoNormal': (
        'rl_server.algorithms.td3.mujoco_normal:MujocoNormalQNet',
        'rl_server.algorithms.td3.mujoco_normal:MujocoNormalQAgent',
        'rl_server.algorithms.td3.mujoco_normal:MujocoNormalQCalculate',
    ),
}


def _load_symbol(path: str):
    module_name, symbol_name = path.split(':', 1)
    return getattr(import_module(module_name), symbol_name)


def load_builtin_spec(name: str) -> AlgorithmSpec:
    """Load one built-in implementation without importing unrelated algorithms."""
    net_path, agent_path, learner_path = BUILTIN_ALGORITHMS[name]
    net_cls = _load_symbol(net_path)
    agent_cls = _load_symbol(agent_path)
    learner_cls = _load_symbol(learner_path)
    return AlgorithmSpec(
        name=name,
        create_net=lambda context: net_cls(),
        create_agent=lambda context, net, is_checker: agent_cls(net, is_checker),
        create_learner=lambda context, net: learner_cls(net),
        capabilities=frozenset({'sample', 'learn', 'evaluate'}),
        source='builtin',
    )
