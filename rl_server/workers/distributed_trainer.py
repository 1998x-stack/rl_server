"""Redis-backed trainer that closes the distributed training pipeline."""
from rl_server.algorithms import create_calculate, create_net
from rl_server.transport.redis_cache import RedisCache
from rl_server.transport.adapters import (
    RedisControlStore,
    RedisExperienceQueue,
    RedisGradientQueue,
    RedisModelStore,
)
from rl_server.utils.logging import Log
from rl_server.utils.process import should_exit
from rl_server.core.model_sync import ModelSynchronizer


class DistributedTrainer:
    """Consume experiences, calculate gradients, and publish them to Redis."""

    def __init__(
        self,
        env_name,
        model_redis_config=None,
        exps_redis_config=None,
        grads_redis_config=None,
        log: Log = None,
        model_redis=None,
        exps_redis=None,
        grads_redis=None,
        transports=None,
    ):
        self.env_name = env_name
        self.log = log or Log('distributed_trainer')
        self.net = create_net(env_name)
        self.calculate = create_calculate(env_name, self.net)
        if transports is not None:
            self.models = transports.models
            self.control = transports.control
            self.experiences = transports.experiences
            self.gradients = transports.gradients
            self.model_redis = self.exps_redis = self.grads_redis = None
        else:
            self.model_redis = model_redis or RedisCache(self.log, model_redis_config)
            self.exps_redis = exps_redis or RedisCache(self.log, exps_redis_config)
            self.grads_redis = grads_redis or RedisCache(self.log, grads_redis_config)
            self.models = RedisModelStore(self.model_redis)
            self.control = RedisControlStore(self.model_redis)
            self.experiences = RedisExperienceQueue(self.exps_redis)
            self.gradients = RedisGradientQueue(self.grads_redis)
        self.model_dict = {'TRAIN_VERSION': 0}
        self.model_sync = ModelSynchronizer(self.models, self.net)

    def sync_model(self) -> None:
        """Load a newly published model, if one exists."""
        if self.model_sync.sync():
            self.model_dict['TRAIN_VERSION'] = self.model_sync.version

    def run_once(self) -> bool:
        """Process at most one experience message; return whether work was done."""
        self.sync_model()
        if not self.model_sync.loaded:
            return False
        samples, sample_version = self.experiences.get()
        if samples is None:
            return False

        grads_list, grads_version = self.calculate.generate_grads(samples, self.model_dict)
        for grads in grads_list:
            self.gradients.put(grads, grads_version, sample_version)
        return True

    def run(self) -> None:
        """Run until a local signal or the distributed control flag requests exit."""
        self.log.info(f"Distributed trainer starting for env: {self.env_name}")
        while not should_exit():
            try:
                if self.control.shutdown_requested():
                    break
                self.run_once()
            except Exception:
                self.log.exception("Distributed trainer iteration failed")
        self.log.info("Distributed trainer exited")
