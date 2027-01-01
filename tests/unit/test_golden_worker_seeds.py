"""Each worker role/id gets an independent deterministic seed derived from run seed."""
from unittest.mock import MagicMock

from rl_server.utils.process import derive_worker_seed
from rl_server.workers import checker as checker_module
from rl_server.workers import sampler as sampler_module
from rl_server.workers import trainer as trainer_module


def test_derive_worker_seed_is_independent_and_deterministic(monkeypatch):
    monkeypatch.setenv("RL_SERVER_SEED", "1234")
    seeds = {
        derive_worker_seed("sampler", 0),
        derive_worker_seed("sampler", 1),
        derive_worker_seed("trainer", 0),
        derive_worker_seed("checker", 0),
    }
    assert len(seeds) == 4
    assert derive_worker_seed("sampler", 2) == derive_worker_seed("sampler", 2)
    assert derive_worker_seed("sampler", 0, run_seed=99) != derive_worker_seed("sampler", 0, run_seed=1234)


def test_sampler_worker_uses_identity_seed(monkeypatch):
    seen = []
    monkeypatch.setenv("RL_SERVER_SEED", "1234")
    monkeypatch.setattr(sampler_module, "setup_seed", lambda seed=None: seen.append(seed))
    monkeypatch.setattr(sampler_module, "create_agent", lambda *a, **k: MagicMock())
    worker = sampler_module.SamplerWorker.__new__(sampler_module.SamplerWorker)
    worker.sampler_id = 2
    worker.env_name = "DQNGymClassic"
    worker.share_model = MagicMock()
    worker.model_dict = {"is_exit": True, "TRAIN_VERSION": 0}
    worker.log = MagicMock()
    worker.process_function()
    assert seen == [derive_worker_seed("sampler", 2)]


def test_trainer_worker_uses_identity_seed(monkeypatch):
    seen = []
    monkeypatch.setenv("RL_SERVER_SEED", "1234")
    monkeypatch.setattr(trainer_module, "setup_seed", lambda seed=None: seen.append(seed))
    monkeypatch.setattr(trainer_module, "create_calculate", lambda *a, **k: MagicMock())
    worker = trainer_module.TrainerWorker.__new__(trainer_module.TrainerWorker)
    worker.trainer_id = 3
    worker.env_name = "DQNGymClassic"
    worker.share_model = MagicMock()
    worker.sample_queue = MagicMock()
    worker.grads_queue = MagicMock()
    worker.model_dict = {"is_exit": True, "TRAIN_VERSION": 0}
    worker.log = MagicMock()
    worker.process_function()
    assert seen == [derive_worker_seed("trainer", 3)]


def test_checker_worker_uses_identity_seed(monkeypatch):
    seen = []
    monkeypatch.setenv("RL_SERVER_SEED", "1234")
    monkeypatch.setattr(checker_module, "setup_seed", lambda seed=None: seen.append(seed))
    monkeypatch.setattr(checker_module, "create_net", lambda *a, **k: MagicMock())
    monkeypatch.setattr(checker_module, "create_agent", lambda *a, **k: MagicMock())
    monkeypatch.setattr(checker_module, "SummaryWriter", lambda *a, **k: MagicMock())
    worker = checker_module.CheckerWorker.__new__(checker_module.CheckerWorker)
    worker.env_name = "DQNGymClassic"
    worker.share_model = MagicMock()
    worker.model_dict = {"is_exit": True, "TRAIN_VERSION": 0}
    worker.log = MagicMock()
    worker.comment = "checker"
    worker.self_version = 0
    worker.process_function()
    assert seen == [derive_worker_seed("checker", 0)]
