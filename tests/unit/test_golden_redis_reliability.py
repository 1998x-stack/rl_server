"""Independent reliability tests for Redis transport: retry, ack, bounds, safety."""
import os
import zlib
import pickle
from unittest.mock import MagicMock, patch

import fakeredis
import numpy as np
import pytest
import redis

from rl_server.transport import redis_cache as rc
from rl_server.transport.redis_cache import (
    PayloadTooLargeError,
    RedisCache,
    RedisTransportError,
)
from rl_server.utils.logging import Log

_TRIGGERED = []


def _evil_exec():
    _TRIGGERED.append("executed")
    return "payload"


class _Evil:
    def __reduce__(self):
        return (_evil_exec, ())


def _cache(namespace="run_a", **config_extra):
    cache = RedisCache.__new__(RedisCache)
    cache.log = MagicMock()
    cache.redis_config = {"ip": "localhost", "port": 6379, "db": 0, "pw": "",
                          "namespace": namespace, **config_extra}
    cache.namespace = namespace
    cache.max_message_bytes = int(config_extra.get("max_message_bytes", 1024 * 1024))
    cache.visibility_timeout = 60.0
    cache.conn = fakeredis.FakeRedis()
    cache._pop_exps_timeouts = 0
    cache._pop_grads_timeouts = 0
    cache.last_exps_receipt = None
    cache.last_grads_receipt = None
    return cache


def test_push_grads_connection_error_is_retried_three_times_then_raised():
    cache = _cache()
    calls = []

    class Conn:
        def lpush(self, *a):
            calls.append(1)
            raise redis.ConnectionError("injected")

        def close(self):
            pass

        def ping(self):
            raise redis.ConnectionError("down")

    cache.conn = Conn()
    cache._reconnect = lambda: None
    with patch.object(rc._time, "sleep", lambda *a, **k: None):
        with pytest.raises(redis.ConnectionError):
            cache.push_grads([np.array([1.0], dtype=np.float32)], 0, 0)
    assert len(calls) == 3, f"expected 3 retry attempts, got {len(calls)}"


def test_reliable_pop_ack_and_stale_recovery():
    cache = _cache()
    assert cache.push_exps([[1, 2]], sample_version=3)
    exps, version = cache.pop_exps(timeout=1)
    assert exps == [[1, 2]] and version == 3
    key = cache._key("exps")
    assert cache.conn.llen(key) == 0
    assert cache.conn.llen(key + ":processing") == 1
    receipt = cache.last_exps_receipt
    assert isinstance(receipt, dict) and receipt["message_id"]
    # Simulated consumer crash before ack: recovery requeues the message.
    assert cache.recover_stale("exps", visibility_timeout=0) == 1
    assert cache.conn.llen(key) == 1
    assert cache.conn.llen(key + ":processing") == 0
    exps2, version2 = cache.pop_exps(timeout=1)
    assert exps2 == exps and version2 == version
    assert cache.ack_exps() is True
    assert cache.conn.llen(key + ":processing") == 0
    assert cache.recover_stale("exps", visibility_timeout=0) == 0


def test_reconnect_preserves_pool_size_and_socket_timeouts():
    cache = RedisCache.__new__(RedisCache)
    cache.log = MagicMock()
    cache.namespace = ""
    cache.redis_config = {
        "ip": "localhost", "port": 6379, "db": 0, "pw": "",
        "pool_size": 7, "socket_timeout": 3, "socket_connect_timeout": 2,
        "health_check_interval": 15,
    }
    old = MagicMock()
    cache.conn = old
    cache._reconnect()
    assert cache.pool.max_connections == 7
    assert cache.pool.connection_kwargs["socket_timeout"] == 3
    assert cache.pool.connection_kwargs["socket_connect_timeout"] == 2
    assert cache.conn is not old


def test_grads_queue_is_bounded_and_oversized_payload_rejected():
    cache = _cache()
    grads = [np.zeros((2,), dtype=np.float32)]
    assert cache.push_grads(grads, 1, 1, max_queue_size=1) is True
    assert cache.push_grads(grads, 1, 1, max_queue_size=1) is False
    assert cache.conn.llen(cache._key("grads")) == 1

    cache.max_message_bytes = 1024
    big = os.urandom(6000).hex()
    with pytest.raises(PayloadTooLargeError):
        cache.push_exps([[big]], 1)
    assert cache.conn.llen(cache._key("exps")) == 0


def test_watch_contention_retries_are_bounded():
    cache = _cache()
    watch_calls = []

    class Pipe:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def watch(self, key):
            watch_calls.append(key)
            raise redis.WatchError("contention")

        def unwatch(self):
            pass

        def multi(self):
            pass

        def llen(self, key):
            return 0

        def lpush(self, key, val):
            pass

        def execute(self):
            pass

    class Conn:
        def pipeline(self):
            return Pipe()

    cache.conn = Conn()
    assert cache.push_exps([[1]], 1, max_queue_size=2) is False
    assert len(watch_calls) == rc.WATCH_MAX_RETRIES


def test_empty_pop_is_distinct_from_corrupt_payload_error():
    cache = _cache()
    cache.conn.brpoplpush = lambda *a, **k: None
    assert cache.pop_exps(timeout=1) == (None, None)

    cache2 = _cache()
    cache2.conn.lpush(cache2._key("exps"), b"not-a-valid-payload")
    with pytest.raises(RedisTransportError):
        cache2.pop_exps(timeout=1)
    assert cache2.conn.llen(cache2._key("exps") + ":deadletter") == 1


def test_legacy_pickle_payload_is_never_unpickled():
    _TRIGGERED.clear()
    cache = _cache()
    malicious = zlib.compress(pickle.dumps(_Evil()))
    cache.conn.lpush(cache._key("grads"), malicious)
    with pytest.raises(RedisTransportError):
        cache.pop_grads(timeout=1)
    assert _TRIGGERED == [], "arbitrary pickle code executed!"
    assert cache.conn.llen(cache._key("grads") + ":deadletter") == 1


def test_unsupported_objects_are_rejected_by_safe_serializer():
    cache = _cache()
    assert cache.push_exps([[object()]], 1) is False
    assert cache.conn.llen(cache._key("exps")) == 0


def test_message_ids_are_stable_and_dedup_state_recorded():
    cache = _cache()
    assert cache.push_grads([np.array([1.0])], 2, 1)
    grads, grads_version, sample_version = cache.pop_grads(timeout=1)
    assert grads_version == 2 and sample_version == 1
    receipt = cache.last_grads_receipt
    message_id = receipt["message_id"]
    assert receipt["envelope"]["run_id"] == "run_a"
    assert cache.is_processed("grads", message_id) is False
    assert cache.mark_processed("grads", message_id) is True
    assert cache.is_processed("grads", message_id) is True
    assert cache.ack_grads() is True
