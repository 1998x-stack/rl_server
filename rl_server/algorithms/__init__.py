# -*- coding: utf-8 -*-
"""Compatibility facade over the instance-based algorithm factory."""
from dataclasses import replace

import torch

from rl_server.algorithms.builtin import BUILTIN_ALGORITHMS, load_builtin_spec
from rl_server.contracts.algorithm import AlgorithmContext, AlgorithmSpec
from rl_server.core.base import AlgoBaseAgent, AlgoBaseCalculate, AlgoBaseNet
from rl_server.factories.algorithm import AlgorithmFactory, AlgorithmRegistry


default_registry = AlgorithmRegistry()
for _name in BUILTIN_ALGORITHMS:
    default_registry.register_loader(
        _name,
        lambda name=_name: load_builtin_spec(name),
    )

default_factory = AlgorithmFactory(default_registry)
_CONTEXTS: dict[str, AlgorithmContext] = {}

# Backward-compatible private alias. It behaves as a mutable mapping but now
# resolves to AlgorithmSpec objects rather than class tuples.
_REGISTRY = default_registry


def register(env_name, net_cls, agent_cls, calculate_cls):
    """Register legacy classes as an AlgorithmSpec on the default registry."""
    spec = AlgorithmSpec(
        name=env_name,
        create_net=lambda context: net_cls(),
        create_agent=lambda context, net, is_checker: agent_cls(net, is_checker),
        create_learner=lambda context, net: calculate_cls(net),
        source='legacy-register',
    )
    default_registry.register(spec)


def register_spec(spec: AlgorithmSpec, *, replace_existing: bool = False) -> None:
    """Register a first-class algorithm spec on the default registry."""
    default_registry.register(spec, replace=replace_existing)


def set_device(env_name: str, device):
    """Set the construction device in this algorithm's explicit context."""
    try:
        default_registry.resolve(env_name)
    except KeyError as exc:
        raise ValueError(f"Unknown algorithm: {env_name}") from exc
    resolved = torch.device(device) if isinstance(device, str) else device
    current = _CONTEXTS.get(env_name, AlgorithmContext())
    _CONTEXTS[env_name] = replace(current, device=resolved)


def set_context(env_name: str, context: AlgorithmContext) -> None:
    """Set all explicit construction inputs for a compatibility-facade name."""
    if not isinstance(context, AlgorithmContext):
        raise TypeError('context must be an AlgorithmContext')
    try:
        default_registry.resolve(env_name)
    except KeyError as exc:
        raise ValueError(f"Unknown algorithm: {env_name}") from exc
    _CONTEXTS[env_name] = context


def set_context_from_config(env_name: str, config: dict) -> None:
    """Expose runtime configuration to built-in and plugin factories."""
    training = config.get('training', {})
    set_context(
        env_name,
        AlgorithmContext(
            config=config,
            environment=config.get('environment', {}),
            device=torch.device(training.get('device', 'cpu')),
            seed=int(training.get('seed', 1970010101)),
        ),
    )


def create_net(env_name: str) -> AlgoBaseNet:
    """Create a network through the default AlgorithmFactory."""
    return default_factory.create_net(env_name, _CONTEXTS.get(env_name))


def create_agent(
    env_name: str,
    net: AlgoBaseNet,
    is_checker: bool = False,
) -> AlgoBaseAgent:
    """Create an agent through the default AlgorithmFactory."""
    return default_factory.create_agent(
        env_name,
        net,
        is_checker,
        _CONTEXTS.get(env_name),
    )


def create_calculate(env_name: str, net: AlgoBaseNet) -> AlgoBaseCalculate:
    """Create a learner through the default AlgorithmFactory."""
    return default_factory.create_learner(
        env_name,
        net,
        _CONTEXTS.get(env_name),
    )


def _lazy_load(env_name: str):
    """Compatibility hook: resolve one declarative lazy provider."""
    try:
        return default_registry.resolve(env_name)
    except KeyError as exc:
        raise ValueError(f"Unknown algorithm: {env_name}") from exc


__all__ = [
    'AlgorithmContext',
    'AlgorithmFactory',
    'AlgorithmRegistry',
    'AlgorithmSpec',
    'create_agent',
    'create_calculate',
    'create_net',
    'default_factory',
    'default_registry',
    'register',
    'register_spec',
    'set_context',
    'set_context_from_config',
    'set_device',
]
