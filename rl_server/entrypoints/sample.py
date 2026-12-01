# -*- coding: utf-8 -*-
"""独立采样进程入口：通过 Redis 同步模型并上推经验批次。"""
import argparse
import time

from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers, should_exit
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
from rl_server.transport.adapters import RedisControlStore, RedisExperienceQueue, RedisModelStore
from rl_server.core.model_sync import ModelSynchronizer


def parse_args():
    """解析命令行参数。

    Returns:
        含 ``config``、``override``、``env_name`` 的命名空间。
    """
    parser = argparse.ArgumentParser(description='RL Server Sampler')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    parser.add_argument('--override', type=str, default=None,
                        help='Path to override config YAML file')
    parser.add_argument('--env-name', type=str, default=None,
                        help='Override environment name from config')
    return parser.parse_args()


def main():
    """连接模型 Redis 与经验 Redis，循环拉取最新权重并推送经验。"""
    args = parse_args()

    setup_seed()
    setup_signal_handlers()

    config_path = args.config or default_config_path()
    config = load_config(config_path, args.override)
    validate_config(config, mode='sampler')

    sample_log = Log("sample_main")
    bootstrap_plugins(config, default_registry, sample_log)

    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')
    set_context_from_config(env_name, config)
    sample_log.log_info(f"Sampler starting for env: {env_name}")

    model_redis_config = redis_connection_config(config, 'model')
    exps_redis_config = redis_connection_config(config, 'exps')

    sample_net = create_net(env_name)
    sample_agent = create_agent(env_name, sample_net)

    model_redis = RedisCache(sample_log, model_redis_config)
    exps_redis = RedisCache(sample_log, exps_redis_config)
    models = RedisModelStore(model_redis)
    control = RedisControlStore(model_redis)
    experiences = RedisExperienceQueue(exps_redis)

    model_dict = {'TRAIN_VERSION': 0}
    model_sync = ModelSynchronizer(models, sample_net)

    sample_log.log_info("Sampler running")

    while True:
        try:
            if should_exit():
                sample_log.log_info("Sampler shutting down")
                break

            if control.shutdown_requested():
                sample_log.log_info("Exit flag received from Redis")
                break

            if not model_sync.sync():
                time.sleep(0.2)
                continue
            model_dict['TRAIN_VERSION'] = model_sync.version

            exps_list = sample_agent.sample_multi_envs(model_dict)
            if exps_list is not None:
                for exps in exps_list:
                    experiences.put(exps, model_dict['TRAIN_VERSION'])

            time.sleep(0.01)

        except Exception:
            sample_log.log_exception()
            time.sleep(0.5)

    sample_log.log_info("Sampler exited")


if __name__ == '__main__':
    main()
