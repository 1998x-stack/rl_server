"""Independent golden/fault tests for GradsAggregator atomicity and shutdown."""
import collections
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from rl_server.core.gradient_contract import (
    REASON_LAG_INVALID,
    REASON_VERSION_TYPE,
    gradient_batch_rejection,
)
from rl_server.workers.grads_aggregator import GradsAggregator


def _grads_for(net):
    return [np.ones(tuple(p.shape), dtype=np.float32) for p in net.parameters()]


def _make_agg(batch_update_count=1, max_lag=0, net=None):
    agg = GradsAggregator.__new__(GradsAggregator)
    agg.env_name = "DQNGymClassic"
    agg.model_prefix = "test"
    agg.batch_update_count = batch_update_count
    agg.max_gradient_lag = max_lag
    agg.configured_max_gradient_lag = max_lag
    agg.current_train_version = 0
    agg.rejected_gradients = 0
    agg.rejected_reasons = collections.Counter()
    agg.log = MagicMock()
    agg.grads_net = net if net is not None else torch.nn.Linear(4, 2)
    agg.grads_redis = MagicMock()
    agg.model_redis = MagicMock()
    agg.model_redis.set_train_version_model.return_value = True
    agg.model_redis.set_exit_flag.return_value = True
    agg._close_redis = MagicMock()
    return agg


def test_update_state_failure_does_not_publish_or_advance_version():
    agg = _make_agg()
    published = []
    agg.grads_net.update_state = MagicMock(side_effect=RuntimeError("injected optimizer failure"))
    agg.grads_redis.pop_grads.return_value = (_grads_for(agg.grads_net), 0, 0)
    agg.model_redis.set_train_version_model.side_effect = lambda v, m: published.append(v) or True
    checks = iter([False] * 8)

    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        with pytest.raises(RuntimeError):
            agg.run()

    assert published == [], "failed update must never publish a version"
    assert agg.current_train_version == 0
    assert agg.log.exception.called, "update failure must be logged"
    assert agg.log.error.called, "repeated failures must escalate"


def test_accumulated_gradient_overflow_is_rejected_fail_closed():
    agg = _make_agg(batch_update_count=2, max_lag=1)
    agg.grads_net.update_state = MagicMock()
    big = [np.full(tuple(p.shape), 3e38, dtype=np.float32)
           for p in agg.grads_net.parameters()]
    agg.grads_redis.pop_grads.side_effect = [
        (big, 0, 0),
        ([g.copy() for g in big], 0, 0),
        (None, None, None),
    ]
    checks = iter([False, False, False, True])

    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        agg.run()

    assert agg.grads_net.update_state.call_count == 0, (
        "overflowing accumulated gradients must not reach update_state"
    )
    assert agg.current_train_version == 0
    assert agg.log.exception.called or agg.log.error.called


def test_gradient_contract_validates_current_version_and_lag_types():
    param = torch.nn.Parameter(torch.zeros(2))
    grads = [np.ones((2,), dtype=np.float32)]
    assert gradient_batch_rejection(grads, 0, [param], "0", 0) == REASON_VERSION_TYPE
    assert gradient_batch_rejection(grads, 0, [param], 0, "0") == REASON_LAG_INVALID
    assert gradient_batch_rejection(grads, True, [param], 0, 0) == REASON_VERSION_TYPE


def test_aggregator_init_normalizes_string_checkpoint_version():
    config = {"ip": "localhost", "port": "6379", "db": "0", "pw": "", "namespace": ""}
    model_redis = MagicMock()
    model_redis.set_train_version_model.return_value = True
    with patch("rl_server.workers.grads_aggregator.RedisCache", return_value=model_redis), \
         patch("rl_server.workers.grads_aggregator.load_model", return_value="7"):
        agg = GradsAggregator(
            env_name="DQNGymClassic", model_prefix="p",
            grads_redis_config=config, model_redis_config=config,
        )
    assert agg.current_train_version == 7
    assert isinstance(agg.current_train_version, int)


def test_shutdown_reports_save_and_exit_flag_failures():
    agg = _make_agg()
    agg.model_redis.set_exit_flag.return_value = False
    with patch("rl_server.workers.grads_aggregator.save_model", return_value=None):
        agg._shutdown(1, {"updates": 1, "accepted": 1, "rejected": 0})
    # Both save_model (returns None) and set_exit_flag (False) failures must be logged.
    assert agg.log.exception.call_count >= 2
    messages = " ".join(str(c.args[0]) for c in agg.log.exception.call_args_list)
    assert "save_model" in messages
    assert "set_exit_flag" in messages


def test_shutdown_checkpoints_committed_version_not_pending_version():
    agg = _make_agg()
    agg.grads_net.update_state = MagicMock()
    agg.grads_redis.pop_grads.side_effect = [
        (_grads_for(agg.grads_net), 0, 0),
        (None, None, None),
    ]
    saved = []

    def fake_save(model, prefix, version, *a, **k):
        saved.append(version)
        return "/tmp/ckpt.td"

    checks = iter([False, False, True])
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks), \
         patch("rl_server.workers.grads_aggregator.save_model", side_effect=fake_save):
        agg.run()

    assert saved == ["0"], "shutdown must checkpoint committed version, not unpublished pending=1"
    assert agg.current_train_version == 0


def test_update_state_partial_mutation_is_rolled_back():
    net = torch.nn.Linear(4, 2)
    before = {k: v.clone() for k, v in net.state_dict().items()}

    def partial_then_fail(version, grads):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(123.0)
        raise RuntimeError("mutated then failed")

    net.update_state = partial_then_fail
    agg = _make_agg(net=net)
    agg.grads_redis.pop_grads.return_value = (_grads_for(net), 0, 0)
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=lambda: False), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        with pytest.raises(RuntimeError):
            agg.run()
    for key, value in net.state_dict().items():
        assert torch.equal(value, before[key]), f"parameter {key} was not rolled back"


def test_repeated_loop_errors_escalate_instead_of_spinning():
    agg = _make_agg()
    agg.grads_redis.pop_grads.side_effect = RuntimeError("redis pop broken")
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=lambda: False), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        with pytest.raises(RuntimeError, match="loop failures"):
            agg.run()
    assert agg.log.error.called


def test_aggregator_acks_after_publish_and_drops_duplicate_delivery():
    import fakeredis
    from rl_server.transport.redis_cache import RedisCache

    cache = RedisCache.__new__(RedisCache)
    cache.log = MagicMock()
    cache.namespace = "run"
    cache.redis_config = {"ip": "localhost", "port": 6379, "db": 0, "pw": "",
                          "namespace": "run"}
    cache.max_message_bytes = 1024 * 1024
    cache.visibility_timeout = 60.0
    cache.conn = fakeredis.FakeRedis()
    cache._pop_exps_timeouts = 0
    cache._pop_grads_timeouts = 0
    cache.last_exps_receipt = None
    cache.last_grads_receipt = None

    net = torch.nn.Linear(4, 2)
    grads = _grads_for(net)
    assert cache.push_grads(grads, 0, 0, max_queue_size=5)

    agg = _make_agg(batch_update_count=1, max_lag=0, net=net)
    agg.grads_net.update_state = MagicMock()
    agg.grads_redis = cache
    checks = iter([False, False, False, True])
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        agg.run()

    receipt = cache.last_grads_receipt
    assert isinstance(receipt, dict)
    message_id = receipt["message_id"]
    assert cache.conn.llen("run:grads") == 0
    assert cache.conn.llen("run:grads:processing") == 0
    assert cache.is_processed("grads", message_id) is True
    assert agg.current_train_version == 1

    # Duplicate redelivery of the same message must not apply a second update.
    cache.conn.lpush("run:grads", receipt["raw"])
    agg2 = _make_agg(batch_update_count=1, max_lag=0, net=net)
    agg2.grads_net.update_state = MagicMock()
    agg2.grads_redis = cache
    checks2 = iter([False, False, True])
    with patch("rl_server.workers.grads_aggregator.should_exit", side_effect=checks2), \
         patch("rl_server.workers.grads_aggregator.save_model", return_value="/tmp/x.td"):
        agg2.run()
    assert agg2.grads_net.update_state.call_count == 0
    assert cache.conn.llen("run:grads") == 0
    assert cache.conn.llen("run:grads:processing") == 0
