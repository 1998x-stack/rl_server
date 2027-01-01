"""Split-brain / stale-publisher fencing tests for model publication."""
import time
from unittest.mock import MagicMock, patch

import fakeredis
import pytest
import torch

from rl_server.transport.redis_cache import RedisCache
from rl_server.workers.grads_aggregator import GradsAggregator


def _cache(namespace="fence_run"):
    cache = RedisCache.__new__(RedisCache)
    cache.log = MagicMock()
    cache.namespace = namespace
    cache.redis_config = {"ip": "localhost", "port": 6379, "db": 0, "pw": "",
                          "namespace": namespace}
    cache.max_message_bytes = 1024 * 1024
    cache.visibility_timeout = 60.0
    cache.conn = fakeredis.FakeRedis()
    cache._pop_exps_timeouts = 0
    cache._pop_grads_timeouts = 0
    cache.last_exps_receipt = None
    cache.last_grads_receipt = None
    cache.last_publish_error = None
    return cache


def test_lease_and_fencing_prevent_stale_aggregator_publish():
    cache = _cache()
    model_a = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model_a.weight.fill_(1.0)
    model_b = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model_b.weight.fill_(2.0)

    token_a = cache.acquire_publisher_lease("agg-a", ttl_ms=5000)
    assert isinstance(token_a, int)
    assert cache.acquire_publisher_lease("agg-b", ttl_ms=5000) is None

    assert cache.set_train_version_model(
        1, model_a, lease_owner="agg-a", fencing_token=token_a) is True
    assert cache.get_train_version() == 1

    # agg-b acquires after expiry; fencing token increments.
    assert cache.release_publisher_lease("agg-a", token_a) is True
    token_b = cache.acquire_publisher_lease("agg-b", ttl_ms=5000)
    assert isinstance(token_b, int) and token_b > token_a
    assert cache.set_train_version_model(
        2, model_b, lease_owner="agg-b", fencing_token=token_b) is True
    assert cache.get_train_version() == 2

    # stale agg-a with old token cannot publish or renew.
    assert cache.set_train_version_model(
        3, model_a, lease_owner="agg-a", fencing_token=token_a) is False
    assert cache.get_train_version() == 2
    assert cache.renew_publisher_lease("agg-a", token_a, ttl_ms=5000) is False
    assert cache.renew_publisher_lease("agg-b", token_b, ttl_ms=5000) is True

    target = torch.nn.Linear(2, 1)
    assert cache.get_train_snapshot(target) == 2
    assert torch.allclose(target.weight, model_b.weight)


def test_aggregator_publish_uses_lease_and_fails_closed_when_lost():
    net = torch.nn.Linear(2, 1)
    agg = GradsAggregator.__new__(GradsAggregator)
    agg.env_name = "DQNGymClassic"
    agg.model_prefix = "p"
    agg.batch_update_count = 1
    agg.max_gradient_lag = 0
    agg.configured_max_gradient_lag = 0
    agg.current_train_version = 0
    agg.rejected_gradients = 0
    agg.rejected_reasons = {}
    agg.grads_net = net
    agg.log = MagicMock()
    agg._close_redis = MagicMock()
    agg.publisher_owner = "agg-1"
    agg.fencing_token = 7
    agg.lease_ttl_ms = 5000
    agg.lease_renew_interval = 0.0
    agg.last_lease_renew = 0.0
    agg.grads_redis = MagicMock()
    agg.grads_redis.pop_grads.return_value = (None, None, None)
    agg.grads_redis.last_grads_receipt = None
    agg.model_redis = MagicMock()
    agg.model_redis.renew_publisher_lease.return_value = False
    with patch("rl_server.workers.grads_aggregator.should_exit", return_value=False), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        with pytest.raises(RuntimeError, match="lease"):
            agg.run()
    assert agg.model_redis.set_train_version_model.call_count == 0


def test_aggregator_publish_passes_fencing_owner_to_transport():
    net = torch.nn.Linear(2, 1)
    agg = GradsAggregator.__new__(GradsAggregator)
    agg.env_name = "DQNGymClassic"
    agg.model_prefix = "p"
    agg.batch_update_count = 1
    agg.max_gradient_lag = 0
    agg.configured_max_gradient_lag = 0
    agg.current_train_version = 0
    agg.rejected_gradients = 0
    agg.rejected_reasons = {}
    agg.grads_net = net
    agg.grads_net.update_state = MagicMock()
    agg.log = MagicMock()
    agg._close_redis = MagicMock()
    agg.publisher_owner = "agg-1"
    agg.fencing_token = 7
    agg.lease_ttl_ms = 5000
    agg.lease_renew_interval = 100.0
    agg.last_lease_renew = time.time()
    agg.grads_redis = MagicMock()
    grads = [torch.ones_like(p).numpy() for p in agg.grads_net.parameters()]
    agg.grads_redis.pop_grads.side_effect = [(grads, 0, 0), (None, None, None)]
    agg.grads_redis.last_grads_receipt = None
    agg.model_redis = MagicMock()
    agg.model_redis.renew_publisher_lease.return_value = True
    agg.model_redis.set_train_version_model.return_value = True
    checks = iter([False, False, False, True])
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        agg.run()
    assert agg.model_redis.set_train_version_model.call_count == 1
    args, kwargs = agg.model_redis.set_train_version_model.call_args
    assert kwargs.get("lease_owner") == "agg-1"
    assert kwargs.get("fencing_token") == 7
