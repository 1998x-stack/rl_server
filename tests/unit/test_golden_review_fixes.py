"""Regression tests for independent milestone review findings."""
import os
import sys
import time
from unittest.mock import MagicMock, patch

import fakeredis
import numpy as np
import pytest
import torch

from rl_server.algorithms import get_algorithm_revision
from rl_server.algorithms.sac import mujoco_normal as sac
from rl_server.algorithms.td3 import mujoco_normal as td3
from rl_server.entrypoints import trainer as trainer_entrypoint
from rl_server.transport import redis_cache as rc
from rl_server.transport.redis_cache import RedisCache


def _cache_fixture(namespace="review_test"):
    server = fakeredis.FakeServer()
    log = MagicMock()

    def make(db):
        cache = RedisCache.__new__(RedisCache)
        cache.log = log
        cache.namespace = namespace
        cache.redis_config = {"namespace": namespace}
        cache.conn = fakeredis.FakeRedis(server=server, db=db)
        cache._pop_exps_timeouts = 0
        cache._pop_grads_timeouts = 0
        cache.max_message_bytes = 1024 * 1024
        cache.visibility_timeout = 60.0
        cache.last_exps_receipt = None
        cache.last_grads_receipt = None
        return cache

    return make, namespace, log


def _make_trainer(monkeypatch, max_grads_queue_size=None):
    make, namespace, log = _cache_fixture()
    monkeypatch.setattr(
        trainer_entrypoint, "RedisCache",
        lambda _log, config: make(int(config["db"])),
    )
    model_cache, exps_cache, grads_cache = make(0), make(1), make(2)
    from rl_server.algorithms import create_net
    assert model_cache.set_train_version_model(3, create_net("DQNGymClassic"))
    trainer = trainer_entrypoint.RedisTrainer(
        "DQNGymClassic", {
            name: {"host": "localhost", "port": 6379, "db": db,
                   "password": "", "namespace": namespace}
            for db, name in enumerate(("model", "exps", "grads"))
        }, log, max_grads_queue_size=max_grads_queue_size,
    )
    trainer.calculator.num_repeat = 1
    return trainer, exps_cache, grads_cache


def test_trainer_nacks_experience_on_generator_failure(monkeypatch):
    trainer, exps_cache, _ = _make_trainer(monkeypatch)
    samples = [[np.zeros(4, dtype=np.float32), 0, 1.0, i == 10, 3] for i in range(300)]
    assert exps_cache.push_exps(samples, 3)
    trainer.calculator.generate_grads = MagicMock(side_effect=RuntimeError("grad boom"))
    with pytest.raises(RuntimeError, match="grad boom"):
        trainer.run_once()
    key = exps_cache._key("exps")
    assert exps_cache.conn.llen(key) == 1, "failed experience must return to pending queue"
    assert exps_cache.conn.llen(key + ":processing") == 0
    assert exps_cache.conn.hlen(key + ":inflight") == 0


def test_trainer_bounded_grads_queue_and_nack_on_publish_failure(monkeypatch):
    trainer, exps_cache, grads_cache = _make_trainer(monkeypatch, max_grads_queue_size=7)
    samples = [[np.zeros(4, dtype=np.float32), 0, 1.0, i == 10, 3] for i in range(300)]
    assert exps_cache.push_exps(samples, 3)
    calls = []
    monkeypatch.setattr(
        trainer.grads_cache, "push_grads",
        lambda grads, gv, sv, max_queue_size=None: calls.append(max_queue_size) or False,
    )
    with pytest.raises(RuntimeError, match="Unable to publish gradients"):
        trainer.run_once()
    assert calls and calls[0] == 7
    key = exps_cache._key("exps")
    assert exps_cache.conn.llen(key) == 1
    assert exps_cache.conn.llen(key + ":processing") == 0


def test_trainer_recovers_stale_experiences(monkeypatch):
    trainer, exps_cache, _ = _make_trainer(monkeypatch)
    samples = [[np.zeros(4, dtype=np.float32), 0, 1.0, i == 10, 3] for i in range(20)]
    assert exps_cache.push_exps(samples, 3)
    popped, _ = exps_cache.pop_exps(timeout=0)
    assert popped is not None
    key = exps_cache._key("exps")
    msg_id = exps_cache.last_exps_receipt["message_id"]
    exps_cache.conn.hset(key + ":inflight", msg_id, time.time() - 3600)
    recovered = trainer.recover_stale_experiences()
    assert recovered == 1
    assert exps_cache.conn.llen(key) == 1
    assert exps_cache.conn.llen(key + ":processing") == 0


def test_all_algorithm_revisions_explicit_and_distinct():
    envs = ["DQNGymClassic", "DQNAtari", "MujocoNormal", "MujocoBeta",
            "MicroRTS", "SACMujocoNormal", "TD3MujocoNormal"]
    revisions = [get_algorithm_revision(env) for env in envs]
    assert all(r != "r1" for r in revisions), revisions
    assert len(set(revisions)) == len(envs), revisions


def test_redis_retry_logs_active_exception():
    exc_seen = []

    class Log:
        def exception(self, msg=None):
            exc_seen.append(sys.exc_info()[0])

        def warning_throttled(self, *a, **k):
            pass

        def log_info(self, *a, **k):
            pass

        def info_throttled(self, *a, **k):
            pass

    cache = RedisCache.__new__(RedisCache)
    cache.log = Log()
    cache.namespace = "retry_exc"
    cache.redis_config = {"namespace": "retry_exc"}
    cache.max_message_bytes = 1024 * 1024
    cache.visibility_timeout = 60.0

    class Conn:
        def lpush(self, *a):
            raise rc.redis.ConnectionError("down")

        def ping(self):
            raise rc.redis.ConnectionError("down")

        def close(self):
            pass

    cache.conn = Conn()
    cache._reconnect = lambda: None
    with patch.object(rc._time, "sleep", lambda *a, **k: None):
        with pytest.raises(rc.redis.ConnectionError):
            cache.push_exps([[1, 2]], 0)
    assert exc_seen and exc_seen[-1] is rc.redis.ConnectionError, exc_seen


def test_td3_restores_critic_requires_grad_after_nonfinite_actor_loss():
    torch.manual_seed(0)
    net = td3.MujocoNormalQNet()
    calc = td3.MujocoNormalQCalculate(net)
    obs = td3.TRAIN_ENVS[td3.current_env_name].OBS_DIM
    act = td3.TRAIN_ENVS[td3.current_env_name].ACT_DIM
    calc.batch_size = 2
    calc.repeat_time = 1
    calc.calculate_net.mu.forward = lambda states: torch.full(
        (states.shape[0], act), float("nan"), device=states.device)
    data = [[
        np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False, 0.0, 0,
        False, True, np.zeros(obs, np.float32), 0,
    ] for _ in range(2)]
    with pytest.raises(FloatingPointError):
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    critic_params = (list(calc.calculate_net.q1_value.parameters())
                     + list(calc.calculate_net.q2_value.parameters()))
    assert all(p.requires_grad for p in critic_params)


def test_sac_restores_critic_requires_grad_after_nonfinite_actor_loss():
    torch.manual_seed(0)
    net = sac.MujocoNormalQNet()
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    calc.batch_size = 2
    calc.calculate_net.load_state_dict = lambda *a, **k: None

    class BadDist:
        def rsample(self):
            return torch.full((2, act), float("nan"))

        def log_prob(self, x):
            return torch.zeros_like(x)

        def entropy(self):
            return torch.zeros(2, act)

    calc.calculate_net.get_distributions = lambda states: BadDist()
    data = [[np.zeros(obs, np.float32), np.zeros(act, np.float32),
             1.0, False, 0.0, 0, False, True,
             np.zeros(obs, np.float32), 0] for _ in range(2)]
    with pytest.raises(FloatingPointError):
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    critic_params = (list(calc.calculate_net.q1_value.parameters())
                     + list(calc.calculate_net.q2_value.parameters()))
    assert all(p.requires_grad for p in critic_params)


def test_connection_config_plumbs_optional_redis_knobs():
    from rl_server.transport.redis_cache import build_connection_config
    section = {
        "host": "h", "port": 6380, "db": 4, "password": "pw", "namespace": "ns",
        "lease_ttl_ms": 12345, "heartbeat_interval": 2, "stall_timeout": 9,
        "max_message_bytes": 2048, "visibility_timeout": 7, "pool_size": 4,
        "socket_timeout": 3, "socket_connect_timeout": 2,
    }
    cfg = build_connection_config(section, default_db=1)
    assert cfg["ip"] == "h" and cfg["port"] == "6380" and cfg["db"] == "4"
    for key in ("lease_ttl_ms", "heartbeat_interval", "stall_timeout",
                "max_message_bytes", "visibility_timeout", "pool_size",
                "socket_timeout", "socket_connect_timeout"):
        assert cfg[key] == section[key]
