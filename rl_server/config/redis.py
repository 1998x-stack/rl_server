"""Conversion from application configuration to Redis client settings."""
from typing import Dict


def redis_connection_config(config: Dict, channel: str) -> Dict:
    """Return normalized Redis settings for a named channel."""
    channel_config = config['redis'][channel]
    run_id = config.get('runtime', {}).get('run_id', '')
    return {
        'ip': channel_config.get('host', 'localhost'),
        'port': int(channel_config.get('port', 6379)),
        'db': int(channel_config.get('db', 0)),
        'pw': channel_config.get('password', ''),
        'pool_size': int(channel_config.get('pool_size', 10)),
        'namespace': f'rl_server:{run_id}' if run_id else '',
    }
