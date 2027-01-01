# -*- coding: utf-8 -*-
"""梯度聚合服务入口：读取配置并启动 ``GradsAggregator``。"""
import os
import argparse

from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers
from rl_server.config.loader import load_config
from rl_server.config.schema import validate_config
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

    config_path = args.config or os.path.join(
        os.path.abspath(os.path.dirname(__file__)), '..', 'config', 'default.yaml'
    )
    config = load_config(config_path, args.override)
    validate_config(config)

    grads_log = Log.from_config(config, "grads_main")

    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')

    redis_cfg = config.get('redis', {})
    grads_redis_config = {
        'ip': redis_cfg.get('grads', {}).get('host', 'localhost'),
        'port': str(redis_cfg.get('grads', {}).get('port', 6379)),
        'db': str(redis_cfg.get('grads', {}).get('db', 2)),
        'pw': redis_cfg.get('grads', {}).get('password', ''),
        'namespace': redis_cfg.get('grads', {}).get('namespace', ''),
    }
    model_redis_config = {
        'ip': redis_cfg.get('model', {}).get('host', 'localhost'),
        'port': str(redis_cfg.get('model', {}).get('port', 6379)),
        'db': str(redis_cfg.get('model', {}).get('db', 0)),
        'pw': redis_cfg.get('model', {}).get('password', ''),
        'namespace': redis_cfg.get('model', {}).get('namespace', ''),
    }

    batch_count = config.get('training', {}).get('batch_update_grads_server', 10)
    max_gradient_lag = config.get('training', {}).get('max_gradient_lag', 'auto')

    # 启动即写清拓扑与聚合参数，排查时不必再回头读代码。
    grads_log.log_info(
        f"start env={env_name} pid={os.getpid()} prefix={args.prefix} "
        f"grads_redis={grads_redis_config['ip']}:{grads_redis_config['port']}/db{grads_redis_config['db']} "
        f"model_redis={model_redis_config['ip']}:{model_redis_config['port']}/db{model_redis_config['db']} "
        f"namespace={model_redis_config['namespace']} batch_update_count={batch_count} "
        f"max_gradient_lag={max_gradient_lag}"
    )

    aggregator = GradsAggregator(
        env_name=env_name,
        model_prefix=args.prefix,
        grads_redis_config=grads_redis_config,
        model_redis_config=model_redis_config,
        batch_update_count=batch_count,
        max_gradient_lag=max_gradient_lag,
        log=grads_log
    )
    try:
        recovered = aggregator.grads_redis.recover_stale('grads')
        if recovered:
            grads_log.warning(
                f"recovered {recovered} stale in-flight gradient messages on startup")
    except Exception:
        grads_log.exception("startup stale gradient recovery failed")

    aggregator.run()


if __name__ == '__main__':
    main()
