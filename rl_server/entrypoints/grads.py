# -*- coding: utf-8 -*-
"""梯度聚合服务入口：读取配置并启动 ``GradsAggregator``。"""
import argparse

from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers
from rl_server.config.loader import load_config
from rl_server.config.paths import default_config_path
from rl_server.config.schema import validate_config
from rl_server.config.redis import redis_connection_config
from rl_server.factories.runtime import RuntimeFactory
from rl_server.algorithms import default_registry, set_context_from_config
from rl_server.plugins import bootstrap_plugins
from rl_server.workers.grads_aggregator import GradsAggregator


def parse_args():
    """解析命令行参数。

    Returns:
        含 ``config``、``override``、``env_name``、``prefix``。
    """
    parser = argparse.ArgumentParser(description='RL Server Gradient Aggregation')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    parser.add_argument('--override', type=str, default=None,
                        help='Path to override config YAML file')
    parser.add_argument('--env-name', type=str, default=None,
                        help='Override environment name from config')
    parser.add_argument('--prefix', type=str, default='grads_main',
                        help='Model file prefix')
    return parser.parse_args()


def main():
    """根据 YAML 构造双 Redis 配置并运行聚合主循环。"""
    args = parse_args()

    setup_seed()
    setup_signal_handlers()

    config_path = args.config or default_config_path()
    config = load_config(config_path, args.override)
    validate_config(config, mode='grads')

    grads_log = Log("grads_main")
    bootstrap_plugins(config, default_registry, grads_log)

    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')
    set_context_from_config(env_name, config)
    grads_log.log_info(f"Gradient server starting for env: {env_name}")

    grads_redis_config = redis_connection_config(config, 'grads')
    model_redis_config = redis_connection_config(config, 'model')

    batch_count = config.get('training', {}).get('batch_update_grads_server', 10)

    transports = RuntimeFactory().create_transports('distributed', config, grads_log)
    aggregator = GradsAggregator(
        env_name=env_name,
        model_prefix=args.prefix,
        grads_redis_config=grads_redis_config,
        model_redis_config=model_redis_config,
        batch_update_count=batch_count,
        max_gradient_staleness=config.get('training', {}).get('max_gradient_staleness', 10),
        log=grads_log,
        transports=transports,
    )

    aggregator.run()


if __name__ == '__main__':
    main()
