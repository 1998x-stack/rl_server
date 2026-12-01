"""Canonical paths for configuration bundled with :mod:`rl_server`."""
from pathlib import Path


def default_config_path() -> str:
    """Return the absolute path to the package's default YAML config."""
    return str(Path(__file__).with_name("default.yaml"))
