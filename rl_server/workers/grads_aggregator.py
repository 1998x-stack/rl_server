# -*- coding: utf-8 -*-
"""梯度聚合服务：从 Redis 拉取梯度、累加并更新模型，再广播到模型 Redis。
"""
from rl_server.utils.logging import Log
from rl_server.utils.process import should_exit
from rl_server.utils.checkpoint import save_model, load_model
from rl_server.transport.redis_cache import RedisCache
from rl_server.transport.adapters import RedisControlStore, RedisGradientQueue, RedisModelStore
from rl_server.algorithms import create_net
from rl_server.core.gradients import accumulate_gradients, average_gradients, is_stale


class GradsAggregator:
    """维护一份聚合网络，从 ``grads`` Redis 消费梯度，达到批次数后执行 ``update_state`` 并同步到 ``model`` Redis。"""

    def __init__(
        self,
        env_name: str,
        model_prefix: str,
        grads_redis_config: dict,
        model_redis_config: dict,
        batch_update_count: int = 10,
        max_gradient_staleness: int = 10,
        log: Log = None,
        transports=None,
    ):
        """初始化聚合器与双 Redis 连接。

        Args:
            env_name: 用于 ``create_net`` 的环境名。
            model_prefix: 保存检查点时的文件名前缀组成部分。
            grads_redis_config: 梯度队列所在 Redis 配置。
            model_redis_config: 模型广播所在 Redis 配置。
            batch_update_count: 累计多少条梯度后执行一次参数更新。
            log: 可选日志；默认新建 ``Log("grads_aggregator")``。
        """
        self.env_name = env_name
        self.model_prefix = model_prefix
        self.batch_update_count = batch_update_count
        self.max_gradient_staleness = max_gradient_staleness
        self.log = log or Log("grads_aggregator")

        self.grads_net = create_net(env_name)

        self.current_train_version = load_model(
            self.grads_net, f"{model_prefix}_{env_name}"
        )
        if self.current_train_version is None:
            self.log.log_info("No existing model data, starting fresh training")
            self.current_train_version = 0
        else:
            self.current_train_version = int(self.current_train_version)

        if transports is not None:
            self.grads_redis = self.model_redis = None
            self.gradients = transports.gradients
            self.models = transports.models
            self.control = transports.control
        else:
            self.grads_redis = RedisCache(self.log, grads_redis_config)
            self.grads_redis.clear_data()
            self.gradients = RedisGradientQueue(self.grads_redis)

            self.model_redis = RedisCache(self.log, model_redis_config)
            self.model_redis.clear_data()
            self.models = RedisModelStore(self.model_redis)
            self.control = RedisControlStore(self.model_redis)

        self.control.clear_shutdown()
        self.models.publish(self.current_train_version, self.grads_net)

    def run(self):
        """主循环：聚合梯度、更新模型、响应 ``should_exit()`` 时保存并设置退出标志。"""
        self.log.log_info("Starting gradient aggregation server")

        grads_buffer = None
        grads_count = 0

        while True:
            try:
                if should_exit():
                    self.log.log_info("Shutting down gradient aggregation server")

                    save_model(self.grads_net, f"{self.model_prefix}_{self.env_name}",
                               str(self.current_train_version))

                    self.control.request_shutdown()

                    if self.model_redis is not None:
                        del self.model_redis
                    if self.grads_redis is not None:
                        del self.grads_redis

                    self.log.log_info("Gradient aggregation server shutdown complete")
                    break

                if grads_count >= self.batch_update_count:
                    self.current_train_version += 1
                    self.grads_net.update_state(
                        self.current_train_version,
                        average_gradients(grads_buffer, grads_count),
                    )
                    self.models.publish(self.current_train_version, self.grads_net)

                    grads_buffer = None
                    grads_count = 0
                else:
                    grads_item, grads_version, sample_version = self.gradients.get()

                    if grads_item is not None:
                        if (
                            is_stale(grads_version, self.current_train_version, self.max_gradient_staleness)
                            or is_stale(sample_version, self.current_train_version, self.max_gradient_staleness)
                        ):
                            self.log.warning('Discarding stale gradient payload')
                            continue
                        grads_buffer = accumulate_gradients(grads_buffer, grads_item)
                        grads_count += 1

            except Exception:
                self.log.log_exception()

        self.log.log_info("Gradient aggregation server exited")
