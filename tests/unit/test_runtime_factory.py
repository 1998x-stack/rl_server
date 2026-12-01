"""Tests for runtime transport selection and adapter contracts."""
from unittest.mock import MagicMock, patch

import torch

from rl_server.contracts.transport import (
    ControlStore,
    ExperienceQueue,
    GradientQueue,
    ModelStore,
)
from rl_server.factories.runtime import RuntimeFactory, RuntimeRegistry, RuntimeSpec
from rl_server.transport.adapters import TransportBundle


def test_local_runtime_bundle_implements_small_ports():
    config = {'queues': {'len_sample_queue': 2, 'len_grads_queue': 2}}
    bundle = RuntimeFactory().create_transports('local', config, MagicMock())

    assert isinstance(bundle.experiences, ExperienceQueue)
    assert isinstance(bundle.gradients, GradientQueue)
    assert isinstance(bundle.models, ModelStore)
    assert isinstance(bundle.control, ControlStore)

    assert bundle.experiences.put(['sample'], 4)
    assert bundle.experiences.get() == (['sample'], 4)
    assert bundle.gradients.put(['grad'], 5, 4)
    assert bundle.gradients.get() == (['grad'], 5, 4)


def test_in_memory_model_and_control_stores_roundtrip():
    bundle = RuntimeFactory().create_transports('local', {}, MagicMock())
    source = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)

    assert bundle.models.publish(3, source)
    assert bundle.models.version() == 3
    assert bundle.models.load(target)
    assert torch.allclose(source.weight, target.weight)
    assert bundle.control.shutdown_requested() is False
    bundle.control.request_shutdown()
    assert bundle.control.shutdown_requested() is True
    bundle.control.clear_shutdown()
    assert bundle.control.shutdown_requested() is False


def test_distributed_runtime_uses_redis_adapters():
    config = {
        'redis': {
            name: {'host': 'redis', 'port': 6379, 'db': index, 'password': ''}
            for index, name in enumerate(('model', 'exps', 'grads'))
        },
        'runtime': {'run_id': 'test'},
    }
    with patch('rl_server.factories.runtime.RedisCache', side_effect=[MagicMock(), MagicMock(), MagicMock()]):
        bundle = RuntimeFactory().create_transports('distributed', config, MagicMock())

    assert isinstance(bundle.experiences, ExperienceQueue)
    assert isinstance(bundle.gradients, GradientQueue)
    assert isinstance(bundle.models, ModelStore)
    assert isinstance(bundle.control, ControlStore)


def test_custom_runtime_provider_is_pluggable():
    expected = TransportBundle('experiences', 'gradients', 'models', 'control')
    registry = RuntimeRegistry()
    registry.register(RuntimeSpec(
        name='custom',
        create_transports=lambda config, log: expected,
        source='external-test',
    ))

    actual = RuntimeFactory(registry).create_transports('custom', {}, MagicMock())

    assert actual is expected
