"""Instance-based algorithm registry and factory."""
from collections.abc import Iterator, MutableMapping
from threading import RLock
from typing import Callable, Optional

import torch

from rl_server.contracts.algorithm import AlgorithmContext, AlgorithmSpec
from rl_server.core.base import AlgoBaseAgent, AlgoBaseCalculate, AlgoBaseNet


class AlgorithmRegistry(MutableMapping):
    """Thread-safe registry supporting eager specs and lazy spec loaders."""

    def __init__(self):
        self._specs: dict[str, AlgorithmSpec] = {}
        self._loaders: dict[str, Callable[[], AlgorithmSpec]] = {}
        self._lock = RLock()

    def register(self, spec: AlgorithmSpec, *, replace: bool = False) -> None:
        if not isinstance(spec, AlgorithmSpec):
            raise TypeError('Algorithm registry accepts AlgorithmSpec instances')
        if spec.api_version.split('.', 1)[0] != '1':
            raise ValueError(f"Unsupported algorithm API version: {spec.api_version}")
        with self._lock:
            if not replace and (spec.name in self._specs or spec.name in self._loaders):
                raise ValueError(f"Algorithm already registered: {spec.name}")
            self._specs[spec.name] = spec
            self._loaders.pop(spec.name, None)

    def register_loader(
        self,
        name: str,
        loader: Callable[[], AlgorithmSpec],
        *,
        replace: bool = False,
    ) -> None:
        with self._lock:
            if not replace and (name in self._specs or name in self._loaders):
                raise ValueError(f"Algorithm already registered: {name}")
            self._loaders[name] = loader
            self._specs.pop(name, None)

    def resolve(self, name: str) -> AlgorithmSpec:
        with self._lock:
            if name in self._specs:
                return self._specs[name]
            loader = self._loaders.get(name)
            if loader is None:
                raise KeyError(name)
            spec = loader()
            if spec.name != name:
                raise ValueError(
                    f"Algorithm loader for {name!r} returned spec {spec.name!r}"
                )
            if spec.api_version.split('.', 1)[0] != '1':
                raise ValueError(f"Unsupported algorithm API version: {spec.api_version}")
            self._specs[name] = spec
            return spec

    def __getitem__(self, name: str) -> AlgorithmSpec:
        return self.resolve(name)

    def __setitem__(self, name: str, spec: AlgorithmSpec) -> None:
        if name != spec.name:
            raise ValueError('Registry key must match AlgorithmSpec.name')
        self.register(spec, replace=True)

    def __delitem__(self, name: str) -> None:
        with self._lock:
            found = self._specs.pop(name, None)
            loader = self._loaders.pop(name, None)
            if found is None and loader is None:
                raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(tuple(dict.fromkeys((*self._loaders, *self._specs))))

    def __len__(self) -> int:
        with self._lock:
            return len(set(self._loaders) | set(self._specs))


class AlgorithmFactory:
    """Construct validated algorithm components from registered specs."""

    def __init__(self, registry: AlgorithmRegistry):
        self.registry = registry

    def create_net(self, name: str, context: Optional[AlgorithmContext] = None) -> AlgoBaseNet:
        context = context or AlgorithmContext()
        spec = self._resolve(name)
        net = spec.create_net(context)
        if not isinstance(net, AlgoBaseNet):
            raise TypeError(f"{name} net factory returned {type(net).__name__}")
        net = net.to(context.device)
        if hasattr(net, 'device'):
            net.device = context.device
        return net

    def create_agent(
        self,
        name: str,
        net: AlgoBaseNet,
        is_checker: bool = False,
        context: Optional[AlgorithmContext] = None,
    ) -> AlgoBaseAgent:
        context = context or self.context_for(net)
        agent = self._resolve(name).create_agent(context, net, is_checker)
        if not isinstance(agent, AlgoBaseAgent):
            raise TypeError(f"{name} agent factory returned {type(agent).__name__}")
        return agent

    def create_learner(
        self,
        name: str,
        net: AlgoBaseNet,
        context: Optional[AlgorithmContext] = None,
    ) -> AlgoBaseCalculate:
        context = context or self.context_for(net)
        learner = self._resolve(name).create_learner(context, net)
        if not isinstance(learner, AlgoBaseCalculate):
            raise TypeError(f"{name} learner factory returned {type(learner).__name__}")
        return learner

    @staticmethod
    def context_for(net: AlgoBaseNet) -> AlgorithmContext:
        try:
            device = next(net.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
        return AlgorithmContext(device=device)

    def _resolve(self, name: str) -> AlgorithmSpec:
        try:
            return self.registry.resolve(name)
        except KeyError as exc:
            raise ValueError(f"Unknown algorithm: {name}") from exc
