"""Independent golden tests for full checkpoint resume state and compatibility."""
import glob
import random

import numpy as np
import pytest
import torch

from rl_server.core.optim import get_cached_adam
from rl_server.utils import checkpoint
from rl_server.utils.checkpoint import (
    CheckpointCompatibilityError,
    CheckpointLoadError,
    load_model,
    load_model_with_resume,
    save_model,
)
from rl_server.utils.resume_state import collect_resume_state, restore_resume_state


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.fc(x)


def _trained_net_and_opt(seed=0):
    torch.manual_seed(seed)
    net = TinyNet()
    params = list(net.parameters())
    opt = get_cached_adam(net, "main", params, 1e-2)
    x = torch.randn(3, 2)
    loss = (net(x) ** 2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()
    return net, opt


def test_save_normalizes_version_to_int_and_returns_int(tmp_path):
    net = TinyNet()
    path = save_model(net, "ver", "7", base_dir=str(tmp_path))
    assert path is not None
    fresh = TinyNet()
    version = load_model(fresh, "ver", base_dir=str(tmp_path))
    assert version == 7 and isinstance(version, int)


def test_microsecond_timestamps_avoid_same_second_collision(tmp_path):
    net = TinyNet()
    p1 = save_model(net, "dup", "1", base_dir=str(tmp_path), max_versions=10)
    p2 = save_model(net, "dup", "1", base_dir=str(tmp_path), max_versions=10)
    assert p1 and p2 and p1 != p2
    assert len(glob.glob(str(tmp_path / "dup" / "dup_1_*.td"))) == 2


def test_exact_resume_restores_weights_optimizer_counters_rng_and_policy(tmp_path):
    net, opt = _trained_net_and_opt(seed=1)
    saved_weights = {k: v.clone() for k, v in net.state_dict().items()}
    saved_exp_avg = opt.state_dict()["state"][0]["exp_avg"].clone()
    saved_exp_avg_sq = opt.state_dict()["state"][0]["exp_avg_sq"].clone()
    saved_step = opt.state_dict()["state"][0]["step"].clone()

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    _ = random.random(), np.random.rand(), torch.rand(2)
    resume_state = collect_resume_state(
        net,
        counters={"version": 5, "accepted": 10, "rejected": 2},
        replay_policy={"capacity": 128, "policy": "uniform"},
    )
    expected_random = [random.random(), float(np.random.rand()), float(torch.rand(1).item())]

    path = save_model(
        net, "exact", "5", base_dir=str(tmp_path), resume_state=resume_state,
        metadata={"algorithm_revision": "algo-v2", "config_digest": "cfg-digest",
                  "source_sha": "a" * 40},
    )
    assert path is not None

    # Scramble global RNG before restore to prove restoration is real.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    fresh = TinyNet()
    with torch.no_grad():
        for p in fresh.parameters():
            p.zero_()
    fresh_opt = get_cached_adam(fresh, "main", list(fresh.parameters()), 1e-2)
    with torch.no_grad():
        for p in fresh.parameters():
            p.fill_(99.0)
    fresh_opt.state.clear()

    result = load_model_with_resume(
        fresh, "exact", base_dir=str(tmp_path),
        expected_revision="algo-v2", expected_config_digest="cfg-digest",
    )
    assert result is not None
    assert result["version"] == 5
    assert result["metadata"]["algorithm_revision"] == "algo-v2"
    assert result["resume_state"]["counters"]["accepted"] == 10
    assert result["resume_state"]["replay_policy"]["capacity"] == 128
    for key, value in saved_weights.items():
        assert torch.equal(fresh.state_dict()[key], value)

    restored_opt = get_cached_adam(fresh, "main", list(fresh.parameters()), 1e-2)
    restored_state = restored_opt.state_dict()["state"][0]
    assert torch.equal(restored_state["exp_avg"], saved_exp_avg)
    assert torch.equal(restored_state["exp_avg_sq"], saved_exp_avg_sq)
    assert torch.equal(restored_state["step"], saved_step)

    got_random = [random.random(), float(np.random.rand()), float(torch.rand(1).item())]
    assert got_random[0] == expected_random[0]
    assert got_random[1] == expected_random[1]
    assert got_random[2] == pytest.approx(expected_random[2])


def test_incompatible_metadata_fails_without_mutating_live_state(tmp_path):
    net, opt = _trained_net_and_opt(seed=2)
    state = collect_resume_state(net, counters={"version": 3})
    save_model(net, "meta", "3", base_dir=str(tmp_path), resume_state=state,
               metadata={"algorithm_revision": "algo-v2", "config_digest": "cfg-A"})
    fresh = TinyNet()
    with torch.no_grad():
        for p in fresh.parameters():
            p.fill_(7.0)
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    with pytest.raises(CheckpointCompatibilityError):
        load_model_with_resume(fresh, "meta", base_dir=str(tmp_path),
                               expected_revision="algo-v3",
                               expected_config_digest="cfg-A")
    with pytest.raises(CheckpointCompatibilityError):
        load_model_with_resume(fresh, "meta", base_dir=str(tmp_path),
                               expected_revision="algo-v2",
                               expected_config_digest="cfg-B")
    for key, value in fresh.state_dict().items():
        assert torch.equal(value, before[key])


def test_corrupted_resume_blob_fails_closed_without_mutation(tmp_path):
    net = TinyNet()
    save_dir = tmp_path / "corrupt"
    save_dir.mkdir()
    torch.save({
        "format": "rl_server.checkpoint",
        "schema_version": 2,
        "state_dict": net.state_dict(),
        "version": 4,
        "resume_blob": b"not a safe resume payload",
    }, save_dir / "corrupt_4_1.td")
    fresh = TinyNet()
    with torch.no_grad():
        for p in fresh.parameters():
            p.fill_(5.0)
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    with pytest.raises(CheckpointLoadError):
        load_model_with_resume(fresh, "corrupt", base_dir=str(tmp_path))
    for key, value in fresh.state_dict().items():
        assert torch.equal(value, before[key])


def test_legacy_checkpoint_loads_as_warm_start_without_resume_state(tmp_path):
    net, _ = _trained_net_and_opt(seed=3)
    save_dir = tmp_path / "legacy"
    save_dir.mkdir()
    torch.save({"state_dict": net.state_dict(), "version": "3"},
               save_dir / "legacy_3_1.td")
    fresh = TinyNet()
    result = load_model_with_resume(fresh, "legacy", base_dir=str(tmp_path))
    assert result is not None
    assert result["version"] == 3 and isinstance(result["version"], int)
    assert result["resume_state"] is None
    for key, value in net.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value)


def test_disk_exhaustion_during_save_leaves_no_tmp_and_returns_none(tmp_path, monkeypatch):
    net = TinyNet()

    def boom(obj, path):
        # Simulate a partial write then disk-full failure.
        with open(path, "wb") as fh:
            fh.write(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint.torch, "save", boom)
    result = save_model(net, "diskfull", "1", base_dir=str(tmp_path))
    assert result is None
    assert glob.glob(str(tmp_path / "**" / "*.tmp"), recursive=True) == []
