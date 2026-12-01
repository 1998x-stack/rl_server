"""Contract tests for isolated algorithm registries and factories."""
import pytest
import torch

from rl_server.contracts.algorithm import AlgorithmContext, AlgorithmSpec
from rl_server.core.base import AlgoBaseAgent, AlgoBaseCalculate, AlgoBaseNet
from rl_server.factories.algorithm import AlgorithmFactory, AlgorithmRegistry


class DummyNet(AlgoBaseNet):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, states):
        return states

    def update_state(self, version, grads_buffer):
        pass


class DummyAgent(AlgoBaseAgent):
    pass


class DummyLearner(AlgoBaseCalculate):
    pass


def make_spec(name='dummy'):
    return AlgorithmSpec(
        name=name,
        create_net=lambda context: DummyNet(),
        create_agent=lambda context, net, is_checker: DummyAgent(),
        create_learner=lambda context, net: DummyLearner(),
        source='test',
    )


def test_registry_instances_are_isolated():
    first = AlgorithmRegistry()
    second = AlgorithmRegistry()
    first.register(make_spec())

    assert 'dummy' in first
    assert 'dummy' not in second


def test_registry_rejects_duplicate_names():
    registry = AlgorithmRegistry()
    registry.register(make_spec())

    with pytest.raises(ValueError, match='already registered'):
        registry.register(make_spec())


def test_lazy_loader_runs_once():
    calls = []
    registry = AlgorithmRegistry()
    registry.register_loader('dummy', lambda: calls.append(1) or make_spec())

    assert registry.resolve('dummy') is registry.resolve('dummy')
    assert calls == [1]


def test_factory_uses_explicit_context_device():
    registry = AlgorithmRegistry()
    registry.register(make_spec())
    factory = AlgorithmFactory(registry)

    net = factory.create_net(
        'dummy',
        AlgorithmContext(device=torch.device('cpu'), seed=7),
    )

    assert next(net.parameters()).device.type == 'cpu'


def test_factory_validates_component_types():
    registry = AlgorithmRegistry()
    registry.register(AlgorithmSpec(
        name='invalid',
        create_net=lambda context: object(),
        create_agent=lambda context, net, is_checker: DummyAgent(),
        create_learner=lambda context, net: DummyLearner(),
    ))

    with pytest.raises(TypeError, match='net factory'):
        AlgorithmFactory(registry).create_net('invalid')
