# -*- coding: utf-8 -*-
"""配置结构校验：确保运行所需的关键节与键存在。"""
from typing import Dict

# 各运行模式所需的配置路径。模式校验避免本地训练被迫提供 Redis 配置，
# 同时让分布式进程在连接前快速失败。
REQUIRED_PATHS = {
    'common': (
        'training.env_name',
    ),
    'local': (
        'training.num_samplers',
        'training.num_trainers',
        'queues.len_grads_queue',
        'queues.len_sample_queue',
    ),
    'sampler': (
        'redis.model',
        'redis.exps',
    ),
    'trainer': (
        'redis.model',
        'redis.exps',
        'redis.grads',
    ),
    'grads': (
        'redis.model',
        'redis.grads',
    ),
    'check': (),
    'online_check': (
        'redis.model',
    ),
}


def _require_path(config: Dict, path: str) -> None:
    current = config
    for part in path.split('.'):
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"Missing config key: {path}")
        current = current[part]


def _get_path(config: Dict, path: str):
    current = config
    for part in path.split('.'):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _validate_positive_int(config: Dict, path: str, *, allow_zero: bool = False) -> None:
    value = _get_path(config, path)
    if value is None:
        return
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = 'non-negative' if allow_zero else 'positive'
        raise ValueError(f"Config key {path} must be a {qualifier} integer")


def validate_config(config: Dict, mode: str = 'common') -> None:
    """校验配置字典是否包含必需的节与键。

    Args:
        config: 已加载并合并后的配置字典。
        mode: ``local``、``sampler``、``trainer``、``grads`` 或 ``check``。

    Raises:
        ValueError: 当缺少某个必需节，或节内缺少某个必需键时。
    """
    if mode not in REQUIRED_PATHS:
        raise ValueError(f"Unknown config validation mode: {mode}")

    for path in REQUIRED_PATHS['common'] + REQUIRED_PATHS[mode]:
        _require_path(config, path)

    env_name = _get_path(config, 'training.env_name')
    if not isinstance(env_name, str) or not env_name.strip():
        raise ValueError('Config key training.env_name must be a non-empty string')

    device = _get_path(config, 'training.device')
    if device is not None and (not isinstance(device, str) or not device.strip()):
        raise ValueError('Config key training.device must be a non-empty string')
    if mode == 'local' and device is not None and device != 'cpu':
        raise ValueError(
            'Local multiprocessing requires training.device=cpu; use the '
            'distributed runtime for isolated GPU workers'
        )

    for path in (
        'training.num_samplers',
        'training.num_trainers',
        'training.num_update_grads',
        'training.batch_update_grads_server',
        'queues.len_grads_queue',
        'queues.len_sample_queue',
    ):
        _validate_positive_int(config, path)
    _validate_positive_int(
        config, 'training.max_gradient_staleness', allow_zero=True
    )
    _validate_positive_int(config, 'training.checkpoint_interval', allow_zero=True)
    _validate_positive_int(config, 'training.max_versions', allow_zero=True)

    redis_config = config.get('redis', {})
    for channel in ('model', 'exps', 'grads'):
        channel_config = redis_config.get(channel)
        if channel_config is None:
            continue
        if not isinstance(channel_config, dict):
            raise ValueError(f'Config key redis.{channel} must be a mapping')
        try:
            port = int(channel_config.get('port', 6379))
            database = int(channel_config.get('db', 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Redis {channel} port/db must be integers') from exc
        if not 1 <= port <= 65535:
            raise ValueError(f'Redis {channel} port must be between 1 and 65535')
        if database < 0:
            raise ValueError(f'Redis {channel} db must be non-negative')

    plugin_config = config.get('plugins', {})
    if not isinstance(plugin_config, dict):
        raise ValueError('Config key plugins must be a mapping')
    modules = plugin_config.get('modules', [])
    if not isinstance(modules, list) or not all(isinstance(item, str) for item in modules):
        raise ValueError('Config key plugins.modules must be a list of module names')
