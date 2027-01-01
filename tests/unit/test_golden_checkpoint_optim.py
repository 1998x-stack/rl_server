"""Independent tests for checkpoint load atomicity and gradient dtype fidelity."""
import pathlib

import numpy as np
import pytest
import torch

from rl_server.core.optim import assign_gradients
from rl_server.utils.checkpoint import load_model


def test_assign_gradients_preserves_parameter_dtype_and_device():
    param64 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    assign_gradients([param64], [np.ones(2, dtype=np.float32)])
    assert param64.grad is not None
    assert param64.grad.dtype == torch.float64
    assert param64.grad.device == param64.device
    assert torch.allclose(param64.grad, torch.ones(2, dtype=torch.float64))

    param32 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    assign_gradients([param32], [np.ones(2, dtype=np.float64)])
    assert param32.grad.dtype == torch.float32
    assert torch.allclose(param32.grad, torch.ones(2, dtype=torch.float32))


def test_assign_gradients_rejects_shape_mismatch():
    param = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="shape"):
        assign_gradients([param], [np.ones(3, dtype=np.float32)])


def test_load_model_incompatible_shape_leaves_live_model_unchanged(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    state = model.state_dict()
    state["0.weight"] = torch.ones_like(state["0.weight"])
    state["1.weight"] = torch.ones(3, 3)  # incompatible shape
    save_dir = pathlib.Path(tmp_path) / "x"
    save_dir.mkdir(parents=True)
    torch.save({"state_dict": state, "version": "1"}, save_dir / "x_1_a.td")

    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = load_model(model, "x", base_dir=str(tmp_path))
    assert result is None
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), f"{key} was mutated by failed load"


def test_load_model_valid_missing_key_fallback_still_loads(tmp_path):
    model = torch.nn.Linear(2, 1)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    model.register_parameter("log_alpha", torch.nn.Parameter(torch.zeros(())))
    save_dir = pathlib.Path(tmp_path) / "compat"
    save_dir.mkdir(parents=True)
    torch.save({"state_dict": state, "version": 3}, save_dir / "compat_3_1.td")
    loaded = load_model(model, "compat", base_dir=str(tmp_path))
    assert loaded == 3


def test_snapshot_training_state_fast_clone_is_isolated_and_restorable():
    from rl_server.core.optim import (
        get_cached_adam, restore_training_state, snapshot_training_state,
        trainable_parameters,
    )
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    optimizer = get_cached_adam(model, "main", trainable_parameters(model), 1e-2)
    loss = model(torch.ones(2, 2)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    state, opt_states = snapshot_training_state(model)
    exp_avg_before = next(
        entry["exp_avg"].clone() for entry in optimizer.state.values()
        if "exp_avg" in entry
    )
    for entry in optimizer.state.values():
        if "exp_avg" in entry:
            entry["exp_avg"].fill_(99.0)
    with torch.no_grad():
        model.weight.fill_(7.0)
    assert restore_training_state(model, (state, opt_states))
    exp_avg_after = next(
        entry["exp_avg"] for entry in optimizer.state.values()
        if "exp_avg" in entry
    )
    assert torch.equal(exp_avg_after, exp_avg_before)
    assert not torch.allclose(model.weight, torch.full_like(model.weight, 7.0))
