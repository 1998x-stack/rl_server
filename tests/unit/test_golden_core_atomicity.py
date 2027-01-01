"""Independent golden/fault tests for V3 trajectory and config contracts."""
import numpy as np
import pytest

from rl_server.config.loader import load_config
from rl_server.core.trajectory_v3 import RolloutBatch
from rl_server.core.vector_adapter_v3 import VectorTransitionAssembler


def _rollout(versions):
    version_array = np.asarray(versions)
    return RolloutBatch(
        rewards=np.ones((1, 1)), values=np.zeros((1, 1)), next_values=np.zeros((1, 1)),
        terminated=np.zeros((1, 1), bool), truncated=np.zeros((1, 1), bool),
        valid_mask=np.ones((1, 1), bool), policy_versions=version_array,
    )


def test_assembler_failed_batch_leaves_state_unchanged():
    adapter = VectorTransitionAssembler([[1.0], [2.0]], run_id="r", mode="same_step")
    before_current = adapter.current.copy()
    before_steps = adapter.steps.copy()
    before_episodes = adapter.episodes.copy()
    with pytest.raises(ValueError, match="final observation"):
        adapter.step([0, 0], [[10.0], [20.0]], [1, 1], [False, True], [False, False], {})
    assert np.array_equal(adapter.current, before_current)
    assert np.array_equal(adapter.steps, before_steps)
    assert np.array_equal(adapter.episodes, before_episodes)


def test_assembler_valid_batch_still_applies_all_envs_together():
    adapter = VectorTransitionAssembler([[1.0], [2.0]], run_id="r", mode="same_step")
    info = {"final_obs": np.array([[99.0], [88.0]]), "_final_obs": np.array([False, True])}
    out = adapter.step([0, 0], [[10.0], [20.0]], [1, 1], [False, True], [False, False], info)
    assert len(out) == 2
    assert out[1].next_observation[0] == 88.0
    assert np.array_equal(adapter.current, np.array([[10.0], [20.0]]))
    assert adapter.steps.tolist() == [1, 0]
    assert adapter.episodes.tolist() == [0, 1]


@pytest.mark.parametrize("bad_version", [np.nan, np.inf, -np.inf])
def test_rollout_batch_rejects_nonfinite_policy_versions(bad_version):
    with pytest.raises(ValueError, match="version"):
        _rollout([[bad_version]])


def test_rollout_batch_rejects_non_integral_policy_version():
    with pytest.raises(ValueError, match="version"):
        _rollout([[1.5]])


def test_rollout_batch_accepts_valid_zero_version():
    rollout = _rollout([[0]])
    assert rollout.policy_versions[0, 0] == 0


def test_load_config_missing_explicit_override_fails_closed(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("training:\n  env_name: DQNGymClassic\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_config(str(base), str(tmp_path / "missing_override.yaml"))


def test_load_config_none_override_is_optional(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("training:\n  env_name: DQNGymClassic\n", encoding="utf-8")
    cfg = load_config(str(base), None)
    assert cfg["training"]["env_name"] == "DQNGymClassic"
