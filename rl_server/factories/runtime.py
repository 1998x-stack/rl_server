"""Factory for transport bundles used by local and distributed runtimes."""
from dataclasses import dataclass
from typing import Callable
from threading import RLock

import torch.multiprocessing as mp

from rl_server.config.redis import redis_connection_config
from rl_server.transport.adapters import (
    InMemoryControlStore,
    InMemoryModelStore,
    MultiprocessingExperienceQueue,
    MultiprocessingGradientQueue,
    RedisControlStore,
    RedisExperienceQueue,
    RedisGradientQueue,
    RedisModelStore,
    TransportBundle,
)
from rl_server.transport.redis_cache import RedisCache


@dataclass(frozen=True)
class RuntimeSpec:
    name: str
    create_transports: Callable[[dict, object], TransportBundle]
    api_version: str = '1.0'
    source: str = 'builtin'


class RuntimeRegistry:
    """Registry for local, Redis, and externally supplied runtime providers."""

    def __init__(self):
        self._specs: dict[str, RuntimeSpec] = {}
        self._lock = RLock()

    def register(self, spec: RuntimeSpec, *, replace: bool = False) -> None:
        if not isinstance(spec, RuntimeSpec):
            raise TypeError('Runtime registry accepts RuntimeSpec instances')
        if spec.api_version.split('.', 1)[0] != '1':
            raise ValueError(f'Unsupported runtime API version: {spec.api_version}')
        with self._lock:
            if not replace and spec.name in self._specs:
                raise ValueError(f'Runtime already registered: {spec.name}')
            self._specs[spec.name] = spec

    def resolve(self, name: str) -> RuntimeSpec:
        with self._lock:
            try:
                return self._specs[name]
            except KeyError as exc:
                raise ValueError(f'Unknown runtime mode: {name}') from exc


def _create_local(config: dict, log) -> TransportBundle:
    queues = config.get('queues', {})
    exps = mp.Queue(maxsize=queues.get('len_sample_queue', 1000))
    grads = mp.Queue(maxsize=queues.get('len_grads_queue', 1000))
    return TransportBundle(
        experiences=MultiprocessingExperienceQueue(exps),
        gradients=MultiprocessingGradientQueue(grads),
        models=InMemoryModelStore(),
        control=InMemoryControlStore(),
    )


def _create_distributed(config: dict, log) -> TransportBundle:
    model_cache = RedisCache(log, redis_connection_config(config, 'model'))
    exps_cache = RedisCache(log, redis_connection_config(config, 'exps'))
    grads_cache = RedisCache(log, redis_connection_config(config, 'grads'))
    return TransportBundle(
        experiences=RedisExperienceQueue(exps_cache),
        gradients=RedisGradientQueue(grads_cache),
        models=RedisModelStore(model_cache),
        control=RedisControlStore(model_cache),
    )


default_runtime_registry = RuntimeRegistry()
default_runtime_registry.register(RuntimeSpec('local', _create_local))
default_runtime_registry.register(RuntimeSpec('distributed', _create_distributed))


class RuntimeFactory:
    """Build transports through a replaceable runtime provider registry."""

    def __init__(self, registry: RuntimeRegistry = None):
        self.registry = registry or default_runtime_registry

    def create_transports(self, mode: str, config: dict, log) -> TransportBundle:
        return self.registry.resolve(mode).create_transports(config, log)
