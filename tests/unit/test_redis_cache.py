"""``rl_server.transport.redis_cache`` / Redis 封装单元测试。"""
import torch
import pytest

try:
    import fakeredis
    HAS_FAKEREDIS = True
except ImportError:
    HAS_FAKEREDIS = False

from rl_server.utils.logging import Log


@pytest.fixture
def fake_redis_cache():
    if not HAS_FAKEREDIS:
        pytest.skip("fakeredis not installed")
    from rl_server.transport.redis_cache import RedisCache
    log = Log("test_redis")
    config = {'ip': 'localhost', 'port': '6379', 'db': '0', 'pw': ''}
    cache = RedisCache.__new__(RedisCache)
    cache.log = log
    cache.redis_config = config
    cache.conn = fakeredis.FakeRedis()
    return cache


class TestRedisCache:
    def test_namespace_isolates_runs(self, fake_redis_cache):
        fake_redis_cache.namespace = 'rl_server:run-a'
        fake_redis_cache.conn.set('rl_server:run-b:exit', 1)

        fake_redis_cache.set_exit_flag(True)
        fake_redis_cache.clear_data()

        assert fake_redis_cache.conn.get('rl_server:run-a:exit') is None
        assert fake_redis_cache.conn.get('rl_server:run-b:exit') == b'1'

    def test_set_and_get_exit_flag(self, fake_redis_cache):
        cache = fake_redis_cache
        cache.set_exit_flag(True)
        flag = cache.get_exit_flag()
        assert flag == 1

    def test_set_exit_flag_false(self, fake_redis_cache):
        cache = fake_redis_cache
        cache.set_exit_flag(False)
        flag = cache.get_exit_flag()
        assert flag == 0

    def test_get_exit_flag_when_not_set(self, fake_redis_cache):
        cache = fake_redis_cache
        flag = cache.get_exit_flag()
        assert flag is None

    def test_set_and_get_train_version_model(self, fake_redis_cache):
        cache = fake_redis_cache
        model = torch.nn.Linear(4, 2)
        cache.set_train_version_model(5, model)
        version = cache.get_train_version()
        assert version == 5

    def test_get_train_model_loads_state(self, fake_redis_cache):
        cache = fake_redis_cache
        model = torch.nn.Linear(4, 2)
        original_weight = model.weight.data.clone()
        cache.set_train_version_model(1, model)

        fresh_model = torch.nn.Linear(4, 2)
        result = cache.get_train_model(fresh_model)
        assert result is True
        assert torch.allclose(original_weight, fresh_model.weight.data)

    def test_get_train_version_model_returns_atomic_snapshot(self, fake_redis_cache):
        model = torch.nn.Linear(4, 2)
        expected = model.weight.detach().clone()
        fake_redis_cache.set_train_version_model(0, model)
        restored = torch.nn.Linear(4, 2)

        version = fake_redis_cache.get_train_version_model(restored)

        assert version == 0
        assert torch.allclose(restored.weight, expected)

    def test_get_train_model_when_not_set(self, fake_redis_cache):
        cache = fake_redis_cache
        model = torch.nn.Linear(4, 2)
        result = cache.get_train_model(model)
        assert result is False

    def test_get_train_version_when_not_set(self, fake_redis_cache):
        cache = fake_redis_cache
        version = cache.get_train_version()
        assert version is None

    def test_push_and_pop_exps(self, fake_redis_cache):
        cache = fake_redis_cache
        exps = [[1, 2, 3], [4, 5, 6]]
        cache.push_exps(exps, sample_version=1)
        assert cache.conn.llen('exps') == 1

    def test_push_and_pop_grads(self, fake_redis_cache):
        cache = fake_redis_cache
        grads = [[0.1, 0.2], [0.3, 0.4]]
        cache.push_grads(grads, grads_version=2, sample_version=1)
        assert cache.conn.llen('grads') == 1

    def test_clear_data(self, fake_redis_cache):
        cache = fake_redis_cache
        cache.conn.set('test_key', 'test_value')
        cache.clear_data()
        assert cache.conn.get('test_key') == b'test_value'

    def test_health_check(self, fake_redis_cache):
        cache = fake_redis_cache
        assert cache.health_check() is True

    def test_version_name_constants(self):
        from rl_server.transport.redis_cache import RedisCache
        assert RedisCache.version_name == 'version'
        assert RedisCache.model_name == 'model'
        assert RedisCache.exps_name == 'exps'
        assert RedisCache.exit_flag_name == 'exit'
        assert RedisCache.train_version_name == 'TRAIN_VERSION'
        assert RedisCache.grads_name == 'grads'
