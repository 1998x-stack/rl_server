"""Tests for package and development-module plugin discovery."""
import sys
from types import ModuleType

from rl_server.contracts.algorithm import AlgorithmSpec
from rl_server.factories.algorithm import AlgorithmRegistry
from rl_server.plugins import PluginManager, bootstrap_plugins
from tests.unit.test_algorithm_factory import DummyAgent, DummyLearner, DummyNet


def spec(name):
    return AlgorithmSpec(
        name=name,
        create_net=lambda context: DummyNet(),
        create_agent=lambda context, net, is_checker: DummyAgent(),
        create_learner=lambda context, net: DummyLearner(),
        source='external-test',
    )


class FakeEntryPoint:
    name = 'external'
    value = 'external_package:plugin'

    def load(self):
        return lambda: spec('external')


class FakeEntryPoints(list):
    def select(self, **kwargs):
        return self if kwargs['group'] == 'rl_server.algorithms' else []


def test_entry_point_discovery_registers_spec(monkeypatch):
    monkeypatch.setattr(
        'rl_server.plugins.metadata.entry_points',
        lambda: FakeEntryPoints([FakeEntryPoint()]),
    )
    registry = AlgorithmRegistry()

    results = PluginManager(registry).load_entry_points()

    assert results[0].loaded is True
    assert registry.resolve('external').source == 'external-test'


def test_development_module_callback_can_register(monkeypatch):
    module = ModuleType('test_rl_plugin')
    module.register = lambda registry: registry.register(spec('development'))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry = AlgorithmRegistry()

    result = PluginManager(registry).load_modules([module.__name__])[0]

    assert result.loaded is True
    assert 'development' in registry


def test_plugin_failure_is_isolated_by_default(monkeypatch):
    module = ModuleType('broken_rl_plugin')
    module.plugin = lambda: (_ for _ in ()).throw(RuntimeError('broken plugin'))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    result = PluginManager(AlgorithmRegistry()).load_modules([module.__name__])[0]

    assert result.loaded is False
    assert 'broken plugin' in result.error


def test_allowlist_skips_unapproved_entry_point(monkeypatch):
    monkeypatch.setattr(
        'rl_server.plugins.metadata.entry_points',
        lambda: FakeEntryPoints([FakeEntryPoint()]),
    )

    result = PluginManager(
        AlgorithmRegistry(), allowlist={'approved'}
    ).load_entry_points()[0]

    assert result.loaded is False
    assert result.error == 'not allowlisted'


def test_application_bootstrap_loads_configured_module_once(monkeypatch):
    monkeypatch.setattr(
        'rl_server.plugins.metadata.entry_points',
        lambda: FakeEntryPoints(),
    )
    module = ModuleType('configured_rl_plugin')
    calls = []

    def register(registry):
        calls.append(1)
        registry.register(spec('configured'))

    module.register = register
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry = AlgorithmRegistry()
    config = {'plugins': {'modules': [module.__name__]}}

    bootstrap_plugins(config, registry)
    bootstrap_plugins(config, registry)

    assert calls == [1]
    assert 'configured' in registry


def test_application_bootstrap_can_add_module_later(monkeypatch):
    monkeypatch.setattr(
        'rl_server.plugins.metadata.entry_points',
        lambda: FakeEntryPoints(),
    )
    first = ModuleType('first_configured_plugin')
    first.register = lambda registry: registry.register(spec('first'))
    second = ModuleType('second_configured_plugin')
    second.register = lambda registry: registry.register(spec('second'))
    monkeypatch.setitem(sys.modules, first.__name__, first)
    monkeypatch.setitem(sys.modules, second.__name__, second)
    registry = AlgorithmRegistry()

    bootstrap_plugins({'plugins': {'modules': [first.__name__]}}, registry)
    bootstrap_plugins(
        {'plugins': {'modules': [first.__name__, second.__name__]}}, registry
    )

    assert set(registry) == {'first', 'second'}
