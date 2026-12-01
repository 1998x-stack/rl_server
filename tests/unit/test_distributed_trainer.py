"""Tests for the Redis-backed trainer orchestration."""
from unittest.mock import MagicMock, patch

from rl_server.workers.distributed_trainer import DistributedTrainer


def test_run_once_closes_experience_to_gradient_flow():
    net = MagicMock()
    calculate = MagicMock()
    calculate.generate_grads.return_value = ([['gradient']], 2)
    model_redis = MagicMock()
    model_redis.get_train_version.return_value = 2
    model_redis.get_train_version_model.return_value = 2
    exps_redis = MagicMock()
    exps_redis.pop_exps.return_value = (['sample'], 1)
    grads_redis = MagicMock()

    with patch(
        'rl_server.workers.distributed_trainer.create_net', return_value=net
    ), patch(
        'rl_server.workers.distributed_trainer.create_calculate', return_value=calculate
    ):
        trainer = DistributedTrainer(
            env_name='TestAlgorithm',
            model_redis_config={},
            exps_redis_config={},
            grads_redis_config={},
            model_redis=model_redis,
            exps_redis=exps_redis,
            grads_redis=grads_redis,
            log=MagicMock(),
        )

    assert trainer.run_once() is True
    model_redis.get_train_version_model.assert_called_once_with(net)
    calculate.generate_grads.assert_called_once_with(['sample'], {'TRAIN_VERSION': 2})
    grads_redis.push_grads.assert_called_once_with(['gradient'], 2, 1)


def test_run_once_returns_false_when_queue_times_out():
    with patch(
        'rl_server.workers.distributed_trainer.create_net', return_value=MagicMock()
    ), patch(
        'rl_server.workers.distributed_trainer.create_calculate', return_value=MagicMock()
    ):
        trainer = DistributedTrainer(
            env_name='TestAlgorithm',
            model_redis_config={},
            exps_redis_config={},
            grads_redis_config={},
            model_redis=MagicMock(get_train_version=MagicMock(return_value=None)),
            exps_redis=MagicMock(pop_exps=MagicMock(return_value=(None, None))),
            grads_redis=MagicMock(),
            log=MagicMock(),
        )

    assert trainer.run_once() is False


def test_initial_version_zero_still_loads_published_model():
    net = MagicMock()
    calculate = MagicMock()
    model_redis = MagicMock()
    model_redis.get_train_version.return_value = 0
    model_redis.get_train_version_model.return_value = 0
    exps_redis = MagicMock(pop_exps=MagicMock(return_value=(None, None)))

    with patch(
        'rl_server.workers.distributed_trainer.create_net', return_value=net
    ), patch(
        'rl_server.workers.distributed_trainer.create_calculate', return_value=calculate
    ):
        trainer = DistributedTrainer(
            env_name='TestAlgorithm',
            model_redis_config={},
            exps_redis_config={},
            grads_redis_config={},
            model_redis=model_redis,
            exps_redis=exps_redis,
            grads_redis=MagicMock(),
            log=MagicMock(),
        )

    assert trainer.run_once() is False
    assert trainer.model_sync.loaded is True
    assert trainer.model_dict['TRAIN_VERSION'] == 0
    model_redis.get_train_version_model.assert_called_once_with(net)
