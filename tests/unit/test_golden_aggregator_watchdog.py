"""Aggregator must publish committed-progress heartbeat and fail closed on stalls."""
import collections
from unittest.mock import MagicMock, patch

import fakeredis
import pytest
import torch

from rl_server.transport.redis_cache import RedisCache
from rl_server.workers.grads_aggregator import GradsAggregator


def _cache():
    cache = RedisCache.__new__(RedisCache)
    cache.log = MagicMock()
    cache.redis_config = {"ip": "localhost", "port": 6379, "db": 0, "pw": "",
                          "namespace": "hb_run"}
    cache.namespace = "hb_run"
    cache.conn = fakeredis.FakeRedis()
    return cache


def test_heartbeat_set_get_and_ttl():
    cache = _cache()
    payload = {"committed_version": 7, "updates": 3, "timestamp": 123.0}
    assert cache.set_heartbeat(payload, ttl_seconds=5, owner="pid-1")
    assert cache.get_heartbeat("pid-1") == payload
    assert cache.conn.ttl(cache._key("aggregator_heartbeat:pid-1")) > 0


def _make_agg():
    agg = GradsAggregator.__new__(GradsAggregator)
    agg.env_name = "DQNGymClassic"
    agg.model_prefix = "test"
    agg.batch_update_count = 1
    agg.max_gradient_lag = 0
    agg.configured_max_gradient_lag = 0
    agg.current_train_version = 4
    agg.rejected_gradients = 0
    agg.rejected_reasons = collections.Counter()
    agg.log = MagicMock()
    agg.grads_net = torch.nn.Linear(4, 2)
    agg.grads_redis = MagicMock()
    agg.model_redis = MagicMock()
    agg.model_redis.set_train_version_model.return_value = True
    agg.model_redis.set_exit_flag.return_value = True
    agg._close_redis = MagicMock()
    agg._shutdown = MagicMock()
    return agg


def test_stall_watchdog_fails_closed_and_heartbeat_has_committed_version():
    agg = _make_agg()
    agg.heartbeat_interval = 0.0
    agg.stall_timeout = 1e-9
    agg.grads_redis.pop_grads.return_value = (None, None, None)
    with patch("rl_server.workers.grads_aggregator.should_exit", return_value=False):
        with pytest.raises(RuntimeError, match="stalled"):
            agg.run()
    assert agg.model_redis.set_heartbeat.called
    payload = agg.model_redis.set_heartbeat.call_args[0][0]
    assert payload["committed_version"] == 4
    assert payload["updates"] == 0
    assert "timestamp" in payload
    assert agg._shutdown.called
