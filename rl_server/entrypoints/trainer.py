"""Entrypoint for a Redis-backed distributed trainer."""
import argparse

from rl_server.algorithms import default_registry, set_context_from_config
from rl_server.config.loader import load_config
from rl_server.config.paths import default_config_path
from rl_server.config.schema import validate_config
from rl_server.factories.runtime import RuntimeFactory
from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers
from rl_server.workers.distributed_trainer import DistributedTrainer
from rl_server.plugins import bootstrap_plugins


def parse_args():
    parser = argparse.ArgumentParser(description='RL Server Distributed Trainer')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--override', type=str, default=None)
    parser.add_argument('--env-name', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    setup_seed()
    setup_signal_handlers()

    config = load_config(args.config or default_config_path(), args.override)
    validate_config(config, mode='trainer')
    log = Log('trainer_main')
    bootstrap_plugins(config, default_registry, log)
    env_name = args.env_name or config['training']['env_name']
    set_context_from_config(env_name, config)

    transports = RuntimeFactory().create_transports('distributed', config, log)
    trainer = DistributedTrainer(
        env_name=env_name,
        log=log,
        transports=transports,
    )
    trainer.run()


if __name__ == '__main__':
    main()
