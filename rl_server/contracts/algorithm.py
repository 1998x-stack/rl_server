"""Contracts for algorithm construction and registration."""
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch

from rl_server.core.base import AlgoBaseAgent, AlgoBaseCalculate, AlgoBaseNet


@dataclass(frozen=True)
class AlgorithmContext:
    """Explicit runtime inputs used when constructing algorithm components."""

    config: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, Any] = field(default_factory=dict)
    device: torch.device = field(default_factory=lambda: torch.device('cpu'))
    seed: int = 1970010101


@dataclass(frozen=True)
class AlgorithmSpec:
    """An immutable set of factories implementing one algorithm variant."""

    name: str
    create_net: Callable[[AlgorithmContext], AlgoBaseNet]
    create_agent: Callable[[AlgorithmContext, AlgoBaseNet, bool], AlgoBaseAgent]
    create_learner: Callable[[AlgorithmContext, AlgoBaseNet], AlgoBaseCalculate]
    api_version: str = '1.0'
    capabilities: frozenset[str] = field(default_factory=frozenset)
    source: str = 'builtin'
