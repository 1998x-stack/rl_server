"""Discovery and registration of external rl_server plugins."""
from dataclasses import dataclass
from importlib import import_module, metadata
from inspect import Parameter, signature
from threading import RLock
from typing import Iterable, Optional
import weakref

from rl_server.contracts.algorithm import AlgorithmSpec
from rl_server.factories.algorithm import AlgorithmRegistry


ALGORITHM_ENTRY_POINT_GROUP = 'rl_server.algorithms'
_BOOTSTRAP_STATE = {}
_BOOTSTRAP_LOCK = RLock()


@dataclass(frozen=True)
class PluginLoadResult:
    """Diagnostic result for one discovered plugin."""

    name: str
    source: str
    loaded: bool
    error: Optional[str] = None


class PluginManager:
    """Load algorithm specs from package entry points or development modules."""

    def __init__(
        self,
        registry: AlgorithmRegistry,
        *,
        allow_override: bool = False,
        allowlist: Optional[Iterable[str]] = None,
    ):
        self.registry = registry
        self.allow_override = allow_override
        self.allowlist = set(allowlist) if allowlist is not None else None

    def load_entry_points(self, *, strict: bool = False) -> list[PluginLoadResult]:
        discovered = metadata.entry_points()
        if hasattr(discovered, 'select'):
            entries = discovered.select(group=ALGORITHM_ENTRY_POINT_GROUP)
        else:  # pragma: no cover - compatibility with old importlib_metadata
            entries = discovered.get(ALGORITHM_ENTRY_POINT_GROUP, ())
        return [self._load_entry_point(entry, strict=strict) for entry in entries]

    def load_modules(
        self,
        module_names: Iterable[str],
        *,
        strict: bool = False,
    ) -> list[PluginLoadResult]:
        return [self._load_module(name, strict=strict) for name in module_names]

    def _load_entry_point(self, entry, *, strict: bool) -> PluginLoadResult:
        source = f"entry-point:{getattr(entry, 'value', entry.name)}"
        if self.allowlist is not None and entry.name not in self.allowlist:
            return PluginLoadResult(entry.name, source, False, 'not allowlisted')
        try:
            provider = entry.load()
            self._register_provider(provider)
            return PluginLoadResult(entry.name, source, True)
        except Exception as exc:
            if strict:
                raise
            return PluginLoadResult(entry.name, source, False, str(exc))

    def _load_module(self, module_name: str, *, strict: bool) -> PluginLoadResult:
        source = f'module:{module_name}'
        if self.allowlist is not None and module_name not in self.allowlist:
            return PluginLoadResult(module_name, source, False, 'not allowlisted')
        try:
            module = import_module(module_name)
            provider = getattr(module, 'plugin', None)
            if provider is None:
                provider = getattr(module, 'register', None)
            if provider is None:
                raise TypeError("Plugin module must export 'plugin' or 'register'")
            self._register_provider(provider)
            return PluginLoadResult(module_name, source, True)
        except Exception as exc:
            if strict:
                raise
            return PluginLoadResult(module_name, source, False, str(exc))

    def _register_provider(self, provider) -> None:
        if isinstance(provider, AlgorithmSpec):
            self.registry.register(provider, replace=self.allow_override)
            return
        if callable(provider):
            try:
                parameters = signature(provider).parameters.values()
            except (TypeError, ValueError):
                parameters = ()
            positional = [
                parameter for parameter in parameters
                if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                and parameter.default is Parameter.empty
            ]
            result = provider(self.registry) if positional else provider()
            if isinstance(result, AlgorithmSpec):
                self.registry.register(result, replace=self.allow_override)
                return
            if result is None and positional:
                return
            raise TypeError('Plugin provider did not return AlgorithmSpec')
        if hasattr(provider, 'register'):
            provider.register(self.registry)
            return
        raise TypeError('Plugin provider must be AlgorithmSpec, callable, or registrar')


def bootstrap_plugins(config: dict, registry: AlgorithmRegistry, log=None):
    """Discover plugins once for an application composition root."""
    plugin_config = config.get('plugins', {})
    configured_modules = tuple(plugin_config.get('modules', ()))
    registry_id = id(registry)

    with _BOOTSTRAP_LOCK:
        state = _BOOTSTRAP_STATE.get(registry_id)
        if state is None or state['registry']() is not registry:
            def cleanup(_reference, key=registry_id):
                with _BOOTSTRAP_LOCK:
                    _BOOTSTRAP_STATE.pop(key, None)

            state = {
                'registry': weakref.ref(registry, cleanup),
                'entry_points': False,
                'modules': set(),
            }
            _BOOTSTRAP_STATE[registry_id] = state

        manager = PluginManager(
            registry,
            allow_override=plugin_config.get('allow_override', False),
            allowlist=plugin_config.get('allowlist'),
        )
        strict = plugin_config.get('strict', False)
        results = []
        if not state['entry_points']:
            results.extend(manager.load_entry_points(strict=strict))
            state['entry_points'] = True
        new_modules = [
            name for name in configured_modules if name not in state['modules']
        ]
        results.extend(manager.load_modules(new_modules, strict=strict))
        state['modules'].update(new_modules)

    if log is not None:
        for result in results:
            if not result.loaded:
                log.warning(f"Plugin {result.name} was not loaded: {result.error}")
    return results
