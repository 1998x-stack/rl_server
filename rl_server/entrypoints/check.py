# -*- coding: utf-8 -*-
"""模型评估入口：加载检查点（可选）并在环境中循环评估，写入 TensorBoard。"""
import argparse
import time
from tensorboardX import SummaryWriter

from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers, should_exit
from rl_server.utils.checkpoint import load_model
from rl_server.config.loader import load_config
from rl_server.config.paths import default_config_path
from rl_server.config.schema import validate_config
from rl_server.config.redis import redis_connection_config
from rl_server.algorithms import (
    create_net,
    create_agent,
    default_registry,
    set_context_from_config,
)
from rl_server.plugins import bootstrap_plugins
from rl_server.transport.redis_cache import RedisCache
from rl_server.transport.adapters import RedisControlStore, RedisModelStore
from rl_server.core.model_sync import ModelSynchronizer


def parse_args():
    """解析命令行参数。

    Returns:
        含配置路径、环境名、模型前缀、版本与评估回合数等。
    """
    parser = argparse.ArgumentParser(description='RL Server Model Checker')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    parser.add_argument('--override', type=str, default=None,
                        help='Path to override config YAML file')
    parser.add_argument('--env-name', type=str, default=None,
                        help='Override environment name from config')
    parser.add_argument('--prefix', type=str, default='checker',
                        help='Model file prefix')
    parser.add_argument('--version', type=str, default=None,
                        help='Model version to evaluate')
    parser.add_argument('--episodes', type=int, default=0,
                        help='Number of episodes to evaluate (0 = continuous)')
    parser.add_argument('--online', action='store_true',
                        help='Subscribe to models published through Redis')
    return parser.parse_args()


def main():
    """创建检查智能体，可选加载权重，按回合评估直至信号或达到 ``episodes``。"""
    args = parse_args()

    setup_seed()
    setup_signal_handlers()

    config_path = args.config or default_config_path()
    config = load_config(config_path, args.override)
    validate_config(config, mode='online_check' if args.online else 'check')

    check_log = Log("checker")
    bootstrap_plugins(config, default_registry, check_log)

    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')
    set_context_from_config(env_name, config)
    check_log.log_info(f"Checker starting for env: {env_name}")

    check_net = create_net(env_name)
    check_agent = create_agent(env_name, check_net, is_checker=True)
    model_redis = None
    models = None
    control = None
    model_sync = None
    online_version = None

    if args.online:
        model_redis = RedisCache(
            check_log,
            redis_connection_config(config, 'model'),
        )
        models = RedisModelStore(model_redis)
        control = RedisControlStore(model_redis)
        model_sync = ModelSynchronizer(models, check_net)

    if args.version:
        loaded_version = load_model(check_net, f"{args.prefix}_{env_name}", args.version)
        if loaded_version is None:
            check_log.log_info(f"Could not load model version {args.version}")
        else:
            check_log.log_info(f"Loaded model version {loaded_version}")

    check_net.train(False)
    writer = SummaryWriter(comment="checker")

    episode = 0
    check_log.log_info("Checker running")

    while True:
        try:
            if should_exit():
                check_log.log_info("Checker shutting down")
                break

            if model_redis is not None:
                if control.shutdown_requested():
                    check_log.log_info("Exit flag received from Redis")
                    break
                previous_version = model_sync.version
                if not model_sync.sync():
                    time.sleep(0.2)
                    continue
                if model_sync.version == previous_version:
                    time.sleep(0.2)
                    continue
                online_version = model_sync.version
                check_log.log_info(f"Loaded online model version {online_version}")

            infos = check_agent.check_single_env()
            if isinstance(infos, dict):
                for key, value in infos.items():
                    metric_step = online_version if online_version is not None else episode
                    writer.add_scalar(key, value, metric_step)
                    check_log.log_info(f"Episode {episode}: {key}={value}")

            episode += 1

            if args.episodes > 0 and episode >= args.episodes:
                break

            time.sleep(0.01)

        except Exception:
            check_log.log_exception()
            time.sleep(0.5)

    writer.close()
    check_log.log_info("Checker exited")


if __name__ == '__main__':
    main()
