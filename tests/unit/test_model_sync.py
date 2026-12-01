"""Tests for model/version synchronization."""
from unittest.mock import MagicMock

from rl_server.core.model_sync import ModelSynchronizer


def test_synchronizer_loads_initial_zero_version_once():
    store = MagicMock()
    store.version.return_value = 0
    store.load_latest.return_value = 0
    model = MagicMock()
    synchronizer = ModelSynchronizer(store, model)

    assert synchronizer.sync() is True
    assert synchronizer.sync() is True
    assert synchronizer.version == 0
    store.load_latest.assert_called_once_with(model)


def test_synchronizer_waits_when_nothing_is_published():
    store = MagicMock()
    store.version.return_value = None

    assert ModelSynchronizer(store, MagicMock()).sync() is False
