"""YAML 配置加载与环境变量插值单元测试。"""
import os
import pytest
import tempfile
import yaml

from rl_server.config.loader import load_config, interpolate_env_vars
from rl_server.config.paths import default_config_path
from rl_server.config.schema import validate_config


class TestInterpolateEnvVars:
    def test_simple_substitution(self):
        os.environ['TEST_HOST'] = 'myhost'
        assert interpolate_env_vars('${TEST_HOST}') == 'myhost'
        del os.environ['TEST_HOST']

    def test_default_value(self):
        result = interpolate_env_vars('${NONEXISTENT_VAR:default_val}')
        assert result == 'default_val'

    def test_no_substitution(self):
        assert interpolate_env_vars('plain_string') == 'plain_string'

    def test_empty_default(self):
        result = interpolate_env_vars('${NONEXISTENT_VAR:}')
        assert result == ''

    def test_integer_conversion(self):
        os.environ['TEST_PORT'] = '6379'
        result = interpolate_env_vars('${TEST_PORT:6379}')
        assert result == '6379'
        del os.environ['TEST_PORT']


class TestLoadConfig:
    def test_load_yaml_file(self):
        config_data = {
            'redis': {'host': 'localhost', 'port': 6379},
            'training': {'env_name': 'CartPole'}
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f)
            f.flush()
            config = load_config(f.name)
            assert config['redis']['host'] == 'localhost'
            assert config['training']['env_name'] == 'CartPole'
        os.unlink(f.name)

    def test_env_var_interpolation_in_yaml(self):
        os.environ['TEST_REDIS_HOST'] = 'redis.prod.internal'
        config_data = {'redis': {'host': '${TEST_REDIS_HOST:localhost}'}}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f)
            f.flush()
            config = load_config(f.name)
            assert config['redis']['host'] == 'redis.prod.internal'
        del os.environ['TEST_REDIS_HOST']
        os.unlink(f.name)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config('/nonexistent/path.yaml')

    def test_missing_override_file_raises(self, tmp_path):
        base = tmp_path / 'base.yaml'
        base.write_text('training:\n  env_name: DQN\n')
        with pytest.raises(FileNotFoundError, match='Override config'):
            load_config(str(base), str(tmp_path / 'missing.yaml'))

    def test_merge_configs(self):
        base = {'redis': {'host': 'localhost', 'port': 6379}, 'training': {'lr': 0.001}}
        override = {'redis': {'host': 'prod-host'}}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as bf:
            yaml.dump(base, bf)
            bf.flush()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as of:
            yaml.dump(override, of)
            of.flush()
        config = load_config(bf.name, of.name)
        assert config['redis']['host'] == 'prod-host'
        assert config['redis']['port'] == 6379
        assert config['training']['lr'] == 0.001
        os.unlink(bf.name)
        os.unlink(of.name)


def test_default_config_path_is_loadable_for_every_entrypoint_mode():
    config = load_config(default_config_path())

    for mode in ('local', 'sampler', 'trainer', 'grads', 'check', 'online_check'):
        validate_config(config, mode=mode)


def test_mode_validation_requires_only_relevant_services():
    local_config = {
        'training': {
            'env_name': 'DQNGymClassic',
            'num_samplers': 1,
            'num_trainers': 1,
        },
        'queues': {'len_grads_queue': 1, 'len_sample_queue': 1},
    }

    validate_config(local_config, mode='local')
    with pytest.raises(ValueError, match='redis.model'):
        validate_config(local_config, mode='sampler')


@pytest.mark.parametrize(
    ('path', 'value', 'message'),
    [
        ('training.num_samplers', 0, 'positive integer'),
        ('queues.len_sample_queue', -1, 'positive integer'),
        ('training.max_gradient_staleness', -1, 'non-negative integer'),
    ],
)
def test_config_validation_rejects_invalid_ranges(path, value, message):
    config = load_config(default_config_path())
    section, key = path.split('.')
    config[section][key] = value

    with pytest.raises(ValueError, match=message):
        validate_config(config, mode='local')


def test_config_validation_rejects_invalid_redis_port():
    config = load_config(default_config_path())
    config['redis']['model']['port'] = 70000

    with pytest.raises(ValueError, match='between 1 and 65535'):
        validate_config(config, mode='sampler')


def test_local_mode_rejects_unsafe_cuda_process_sharing():
    config = load_config(default_config_path())
    config['training']['device'] = 'cuda:0'

    with pytest.raises(ValueError, match='Local multiprocessing requires'):
        validate_config(config, mode='local')

    # Distributed workers own their CUDA model and synchronize through Redis.
    validate_config(config, mode='trainer')
