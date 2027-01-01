"""Independent tests for atomic train-loop updates and trainer exit telemetry."""
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from rl_server.entrypoints import train as train_entry


class FailingNet(torch.nn.Module):
    def __init__(self, mutate_then_fail=True, produce_nan=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.bias = torch.nn.Parameter(torch.zeros(2))
        self.mutate_then_fail = mutate_then_fail
        self.produce_nan = produce_nan

    def update_state(self, version, grads):
        with torch.no_grad():
            self.weight.add_(5.0)
            if self.produce_nan:
                self.weight.fill_(float("nan"))
        if self.mutate_then_fail:
            raise RuntimeError("injected failure")


def test_commit_optimizer_update_rolls_back_partial_mutation_and_does_not_advance():
    net = FailingNet(mutate_then_fail=True)
    before = net.weight.detach().clone()
    with pytest.raises(RuntimeError, match="injected failure"):
        train_entry._commit_optimizer_update(net, 4, [np.zeros(2, np.float32)])
    assert torch.equal(net.weight, before), "partial update must roll back"
    # version is only returned after success; caller keeps current_train_version=4


def test_commit_optimizer_update_rejects_nonfinite_parameters():
    net = FailingNet(mutate_then_fail=False, produce_nan=True)
    before = net.weight.detach().clone()
    with pytest.raises(FloatingPointError):
        train_entry._commit_optimizer_update(net, 0, [np.zeros(2, np.float32)])
    assert torch.equal(net.weight, before)


def test_commit_optimizer_update_returns_next_version_on_success():
    class GoodNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def update_state(self, version, grads):
            with torch.no_grad():
                self.weight.add_(1.0)

    net = GoodNet()
    assert train_entry._commit_optimizer_update(net, 7, [np.zeros(1, np.float32)]) == 8
    assert float(net.weight.item()) == 1.0


def test_suggested_lag_defined_once():
    import inspect
    source = inspect.getsource(train_entry)
    assert source.count("def _suggested_lag(") == 1
    assert train_entry._suggested_lag([0, 1, 1]) == "1"


def test_trainer_exit_log_is_emitted(monkeypatch):
    from rl_server.workers import trainer as trainer_module
    from rl_server.workers.trainer import TrainerWorker

    log = MagicMock()
    worker = TrainerWorker.__new__(TrainerWorker)
    worker.trainer_id = 0
    worker.env_name = "DQNGymClassic"
    worker.log = log
    worker.model_dict = {"is_exit": True}
    worker.share_model = MagicMock()
    worker.sample_queue = MagicMock()
    worker.grads_queue = MagicMock()
    monkeypatch.setattr(trainer_module, "setup_seed", lambda *a, **k: None)
    monkeypatch.setattr(trainer_module, "create_calculate", lambda *a, **k: MagicMock())
    worker.process_function()
    messages = [str(call.args[0]) for call in log.log_info.call_args_list if call.args]
    assert any("trainer exit" in msg for msg in messages), messages
