"""Inspect and validate installed rl_server plugins."""
import argparse

from rl_server.algorithms import default_registry
from rl_server.plugins import PluginLoadResult, PluginManager


def parse_args():
    parser = argparse.ArgumentParser(description='RL Server Plugin Diagnostics')
    parser.add_argument('command', choices=('list', 'validate'))
    parser.add_argument('--module', action='append', default=[])
    parser.add_argument('--allow-override', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    manager = PluginManager(default_registry, allow_override=args.allow_override)
    results = manager.load_entry_points(strict=False)
    results.extend(manager.load_modules(args.module, strict=False))

    failures = [result for result in results if not result.loaded]
    if args.command == 'list':
        for name in sorted(default_registry):
            print(name)
        for result in failures:
            print(f"FAILED {result.name}: {result.error}")
        return 0

    for name in sorted(default_registry):
        try:
            spec = default_registry.resolve(name)
            print(f"OK {name} api={spec.api_version} source={spec.source}")
        except Exception as exc:
            failures.append(PluginLoadResult(name, 'registry', False, str(exc)))
            print(f"FAILED {name}: {exc}")
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
