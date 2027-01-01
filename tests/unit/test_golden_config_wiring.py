"""Entrypoint config schema validation must fail closed before workers/Redis."""
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from rl_server.entrypoints import check, grads, sample, train, trainer


def _args(module):
    if module is train:
        return Namespace(config=None, override=None, env_name=None,
                         prefix='p', version=None, resume_mode='resume')
    if module is check:
        return Namespace(config=None, override=None, env_name=None,
                         prefix='p', version=None, episodes=0)
    if module is grads:
        return Namespace(config=None, override=None, env_name=None, prefix='p')
    return Namespace(config=None, override=None, env_name=None)


@pytest.mark.parametrize("module", [train, sample, grads, trainer, check])
def test_entrypoint_rejects_invalid_config_schema(module, monkeypatch):
    monkeypatch.setattr(module, "parse_args", lambda: _args(module))
    monkeypatch.setattr(module, "setup_seed", lambda *a, **k: None)
    monkeypatch.setattr(module, "setup_signal_handlers", lambda *a, **k: None)
    if hasattr(module, "setup_mp"):
        monkeypatch.setattr(module, "setup_mp", lambda *a, **k: None)
    monkeypatch.setattr(module, "load_config", lambda *a, **k: {
        "training": {"env_name": "DQNGymClassic"},  # missing num_samplers/num_trainers
        "redis": {"model": {}, "exps": {}},
    })
    monkeypatch.setattr(module, "Log", MagicMock())
    with pytest.raises(ValueError):
        module.main()
