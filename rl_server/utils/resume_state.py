# -*- coding: utf-8 -*-
"""Full training-resume state capture/restore (optimizers, RNG, counters, policy)."""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, Optional

import numpy as np
import torch

from rl_server.core.optim import get_cached_adam

_TORCH_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

RNG_SCHEMA_VERSION = 1


def _encode_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        dtype_name = str(tensor.dtype).split(".")[-1]
        if dtype_name not in _TORCH_DTYPES:
            raise ValueError(f"unsupported tensor dtype in resume state: {tensor.dtype}")
        return {
            "__rl_torch__": True,
            "dtype": dtype_name,
            "shape": list(tensor.shape),
            "data": tensor.numpy(),
        }
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, tuple):
        return tuple(_encode_value(item) for item in value)
    if isinstance(value, list):
        return [_encode_value(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"resume-state dict keys must be str, got {type(key).__name__}")
            result[key] = _encode_value(item)
        return result
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f"unsupported resume-state value type: {type(value).__name__}")


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("__rl_torch__") is True:
            dtype_name = value.get("dtype")
            dtype = _TORCH_DTYPES.get(dtype_name) if isinstance(dtype_name, str) else None
            if dtype is None:
                raise ValueError(f"unsupported saved tensor dtype: {value.get('dtype')}")
            data = value.get("data")
            if not isinstance(data, np.ndarray):
                data = np.asarray(data)
            tensor = torch.from_numpy(np.ascontiguousarray(data)).to(dtype)
            return tensor.reshape(tuple(value.get("shape", [])))
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_decode_value(item) for item in value)
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def _encode_optimizer(optimizer, id_to_name: Dict[int, str]) -> dict:
    state_dict = optimizer.state_dict()
    params = [param for group in optimizer.param_groups for param in group["params"]]
    names = []
    shapes = []
    for param in params:
        name = id_to_name.get(id(param))
        if name is None:
            raise ValueError("optimizer holds a parameter not registered on the model")
        names.append(name)
        shapes.append(list(param.shape))
    encoded_state = [[int(key), _encode_value(val)]
                     for key, val in state_dict.get("state", {}).items()]
    encoded_groups = []
    for group in state_dict.get("param_groups", []):
        encoded_group = {}
        for key, val in group.items():
            encoded_group[key] = _encode_value(val)
        encoded_groups.append(encoded_group)
    return {
        "param_names": names,
        "param_shapes": shapes,
        "lr": float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0,
        "state_dict": {"state": encoded_state, "param_groups": encoded_groups},
    }


def _decode_optimizer(entry: dict) -> dict:
    state_dict = entry.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("resume optimizer state_dict missing")
    state = {}
    for key, value in state_dict.get("state", []):
        state[int(key)] = _decode_value(value)
    groups = _decode_value(state_dict.get("param_groups", []))
    return {"state": state, "param_groups": groups}


def capture_rng_state() -> dict:
    dir_state = None
    if torch.cuda.is_initialized():
        dir_state = [_encode_value(state) for state in torch.cuda.get_rng_state_all()]
    return {
        "schema_version": RNG_SCHEMA_VERSION,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu().numpy(),
        "torch_cuda": dir_state,
    }


def restore_rng_state(state: dict) -> None:
    if not isinstance(state, dict) or state.get("schema_version") != RNG_SCHEMA_VERSION:
        raise ValueError("invalid RNG resume state")
    random.setstate(tuple(_decode_value(state["python"])))
    numpy_state = state["numpy"]
    if isinstance(numpy_state, list):
        numpy_state = tuple(numpy_state)
    np.random.set_state(numpy_state)
    cpu = _decode_value(state["torch_cpu"])
    if isinstance(cpu, torch.Tensor):
        cpu = cpu.to(torch.uint8)
    else:
        cpu = torch.as_tensor(cpu, dtype=torch.uint8)
    torch.set_rng_state(cpu)
    cuda_states = state.get("torch_cuda")
    if cuda_states and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all([
            torch.as_tensor(_decode_value(item), dtype=torch.uint8)
            for item in cuda_states
        ])


def collect_resume_state(model: torch.nn.Module, counters: Optional[dict] = None,
                         replay_policy: Optional[dict] = None,
                         extra: Optional[dict] = None,
                         include_rng: bool = True) -> dict:
    """Capture optimizer moments, RNG, counters and replay policy for exact resume."""
    named = dict(model.named_parameters())
    id_to_name = {id(param): name for name, param in named.items()}
    optimizer_states = {}
    cache = getattr(model, "_rl_optimizers", None)
    if isinstance(cache, dict):
        for name, entry in cache.items():
            try:
                _fingerprint, optimizer = entry
            except Exception:
                continue
            optimizer_states[str(name)] = _encode_optimizer(optimizer, id_to_name)
    train_optim = getattr(model, "train_optim", None)
    if isinstance(train_optim, torch.optim.Optimizer):
        optimizer_states["__train_optim__"] = _encode_optimizer(train_optim, id_to_name)

    return {
        "schema_version": 1,
        "optimizer_states": optimizer_states,
        "rng_state": _encode_value(capture_rng_state()) if include_rng else None,
        "counters": _encode_value(copy.deepcopy(counters or {})),
        "replay_policy": _encode_value(copy.deepcopy(replay_policy or {})),
        "extra": _encode_value(copy.deepcopy(extra or {})),
    }


def restore_resume_state(model: torch.nn.Module, resume_state: dict,
                         restore_rng: bool = True) -> dict:
    """Restore optimizer moments and RNG state; validates shapes before mutating."""
    if not isinstance(resume_state, dict) or resume_state.get("schema_version") != 1:
        raise ValueError("unsupported resume state schema")
    named = dict(model.named_parameters())
    optimizer_states = resume_state.get("optimizer_states") or {}
    for name, entry in optimizer_states.items():
        names = entry.get("param_names") or []
        shapes = entry.get("param_shapes") or []
        params = []
        for param_name, shape in zip(names, shapes):
            if param_name not in named:
                raise ValueError(f"resume optimizer parameter missing: {param_name}")
            param = named[param_name]
            if list(param.shape) != list(shape):
                raise ValueError(
                    f"resume optimizer shape mismatch {param_name}: "
                    f"expected={list(param.shape)} got={shape}")
            params.append(param)
        if len(params) != len(names):
            raise ValueError("resume optimizer parameter metadata mismatch")
        decoded = _decode_optimizer(entry)
        if name == "__train_optim__":
            optimizer = getattr(model, "train_optim", None)
            if not isinstance(optimizer, torch.optim.Optimizer):
                optimizer = torch.optim.Adam(params, lr=float(entry.get("lr", 1e-3)))
                setattr(model, "train_optim", optimizer)
            optimizer.load_state_dict(decoded)
        else:
            cached = get_cached_adam(model, name, params, float(entry.get("lr", 1e-3)))
            cached.load_state_dict(decoded)
    if restore_rng and resume_state.get("rng_state") is not None:
        rng_state = _decode_value(resume_state["rng_state"])
        restore_rng_state(rng_state)
    return resume_state
