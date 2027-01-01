import collections
import argparse
import os
import time

from rl_server.algorithms import create_calculate, create_net
from rl_server.config.loader import load_config
from rl_server.config.schema import validate_config
from rl_server.transport.redis_cache import RedisCache, build_connection_config
from rl_server.utils.logging import Log
from rl_server.utils.process import setup_seed, setup_signal_handlers, should_exit


def _connection_config(section):
    return build_connection_config(section, default_db=0)


class RedisTrainer:
    def __init__(self, env_name, redis_config, log, max_grads_queue_size=None,
                 max_stale_recovery_interval=60.0):
        self.env_name = env_name
        self.log = log
        self.model = create_net(env_name)
        self.calculator = create_calculate(env_name, self.model)
        self.model_cache = RedisCache(log, _connection_config(redis_config['model']))
        self.exps_cache = RedisCache(log, _connection_config(redis_config['exps']))
        self.grads_cache = RedisCache(log, _connection_config(redis_config['grads']))
        self.model_version = None
        self.max_grads_queue_size = max_grads_queue_size
        self.max_stale_recovery_interval = float(max_stale_recovery_interval)

    def recover_stale_experiences(self):
        """Requeue experiences abandoned by dead consumers; fail soft."""
        try:
            recovered = self.exps_cache.recover_stale('exps')
            if recovered:
                self.log.warning(
                    f"recovered {recovered} stale in-flight experience messages")
            return int(recovered or 0)
        except Exception:
            self.log.exception('stale experience recovery failed')
            return 0

    def run_once(self):
        published_version = self.model_cache.get_train_version()
        if published_version is None:
            return False
        if published_version != self.model_version:
            loaded_version = self.model_cache.get_train_snapshot(self.model)
            if loaded_version is None:
                return False
            self.model_version = loaded_version

        experiences, sample_version = self.exps_cache.pop_exps()
        if experiences is None:
            return False
        receipt = getattr(self.exps_cache, 'last_exps_receipt', None)
        if isinstance(receipt, dict) and receipt.get('message_id'):
            try:
                if self.exps_cache.is_processed('exps', receipt['message_id']):
                    self.exps_cache.ack_receipt(receipt)
                    return False
            except Exception:
                self.log.exception('exps dedup check failed')
        try:
            gradients, _ = self.calculator.generate_grads(
                experiences, {'TRAIN_VERSION': self.model_version}
            )
            for gradient in gradients:
                if not self.grads_cache.push_grads(
                    gradient, self.model_version, sample_version,
                    max_queue_size=self.max_grads_queue_size,
                ):
                    raise RuntimeError('Unable to publish gradients')
        except Exception:
            # Return the experience to pending so a failure never silently loses it
            # and processing/inflight structures do not grow forever.
            if isinstance(receipt, dict) and receipt.get('message_id'):
                self.exps_cache.nack_receipt(receipt)
            raise
        if isinstance(receipt, dict) and receipt.get('message_id'):
            self.exps_cache.mark_processed('exps', receipt['message_id'])
            self.exps_cache.ack_receipt(receipt)
        return True

    def run(self):
        self.log.log_info(
            f"redis trainer running env={self.env_name} pid={os.getpid()}"
        )
        started = time.time()
        last_stale_recovery = time.time()
        stats = collections.Counter()
        while not should_exit():
            try:
                if self.model_cache.get_exit_flag() == 1:
                    self.log.log_info("redis trainer exit flag received")
                    break
                if (self.max_stale_recovery_interval > 0
                        and time.time() - last_stale_recovery >= self.max_stale_recovery_interval):
                    self.recover_stale_experiences()
                    last_stale_recovery = time.time()
                if self.run_once():
                    stats['gradients'] += 1
                    elapsed = max(time.time() - started, 1e-6)
                    self.log.info_throttled(
                        "redis_trainer_progress",
                        f"redis trainer progress version={self.model_version} "
                        f"batches={stats['gradients']} "
                        f"batches_per_sec={stats['gradients'] / elapsed:.2f}",
                        interval=30,
                    )
                else:
                    time.sleep(0.1)
            except Exception:
                # 以前 run_once 出异常会直接冒泡退出，“trainer 静默消失”就是这么来的。
                stats['errors'] += 1
                self.log.exception("redis trainer loop")
                time.sleep(1)

        elapsed = max(time.time() - started, 1e-6)
        self.log.log_info(
            f"redis trainer exited batches={stats['gradients']} errors={stats['errors']} "
            f"elapsed={elapsed:.0f}s"
        )
        self.log.summary({'version': self.model_version, 'batches': stats['gradients']})


def parse_args():
    parser = argparse.ArgumentParser(description='RL Server Redis Trainer')
    parser.add_argument('--config', default=None)
    parser.add_argument('--override', default=None)
    parser.add_argument('--env-name', default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    setup_seed()
    setup_signal_handlers()
    config_path = args.config or os.path.join(
        os.path.abspath(os.path.dirname(__file__)), '..', 'config', 'default.yaml'
    )
    config = load_config(config_path, args.override)
    validate_config(config)
    env_name = args.env_name or config.get('training', {}).get('env_name', 'DQNGymClassic')
    log = Log.from_config(config, 'redis_trainer')
    max_grads_queue_size = config.get('queues', {}).get('len_grads_queue', 1000)
    if max_grads_queue_size is not None and max_grads_queue_size <= 0:
        max_grads_queue_size = None
    log.log_info(
        f"start env={env_name} pid={os.getpid()} grads_queue_limit={max_grads_queue_size}")
    trainer = RedisTrainer(
        env_name, config['redis'], log,
        max_grads_queue_size=max_grads_queue_size)
    trainer.recover_stale_experiences()
    trainer.run()


if __name__ == '__main__':
    main()
