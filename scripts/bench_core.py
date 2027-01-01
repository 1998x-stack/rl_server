#!/usr/bin/env python3
"""Deterministic CPU microbenchmarks for hot RL Server paths.

Usage:
    CUDA_VISIBLE_DEVICES="" python3 scripts/bench_core.py --repeats 5 \
        --json-out .state/evidence/v3/bench.json

Every benchmark is CPU-only, single-threaded, deterministic in its setup, and
repeated >=3 times.  Results report per-call mean/median/min/max/stdev and
relative spread so optimizations can be accepted or reverted by measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def _case_gae_v3():
    from rl_server.core.trajectory_v3 import RolloutBatch, compute_gae

    rng = np.random.default_rng(7)
    t_len, n_envs = 250, 8
    rewards = rng.standard_normal((t_len, n_envs)).astype(np.float32)
    values = rng.standard_normal((t_len, n_envs)).astype(np.float32)
    next_values = rng.standard_normal((t_len, n_envs)).astype(np.float32)
    terminated = np.zeros((t_len, n_envs), dtype=bool)
    terminated[::50, 0] = True
    truncated = np.zeros((t_len, n_envs), dtype=bool)
    truncated[::70, 1] = True
    valid = np.ones((t_len, n_envs), dtype=bool)
    valid[-1, 2] = False
    versions = np.zeros((t_len, n_envs), dtype=np.int64)
    rollout = RolloutBatch(rewards, values, next_values, terminated, truncated, valid, versions)

    def run():
        compute_gae(rollout, gamma=0.99, lam=0.95)

    return run, 200


def _case_gae_torch():
    from rl_server.core.ppo_utils import compute_gae_tensors

    torch.manual_seed(7)
    t_len = 250
    rewards = torch.randn(t_len)
    values = torch.randn(t_len)
    next_values = torch.randn(t_len)
    terminated = torch.zeros(t_len, dtype=torch.bool)
    terminated[::50] = True
    truncated = torch.zeros(t_len, dtype=torch.bool)
    truncated[::70] = True

    def run():
        compute_gae_tensors(rewards, values, next_values, terminated, truncated, 0.99, 0.95)

    return run, 100


def _case_replay_sample():
    from rl_server.core.buffers import Experience, ExperienceBuffer

    rng = np.random.default_rng(11)
    buf = ExperienceBuffer(capacity=20000)
    for i in range(20000):
        state = rng.standard_normal(8).astype(np.float32)
        row = Experience(state, int(i % 4), float(i), False, state + 1,
                         bool(i % 97 == 0), bool(i % 131 == 0))
        buf.buffer.append(row)

    def run():
        buf.sample_transitions(256)

    return run, 200


def _case_safe_dumps():
    from rl_server.transport.serialization import safe_dumps

    rng = np.random.default_rng(13)
    grads = [
        rng.standard_normal((64, 17)).astype(np.float32),
        rng.standard_normal((64,)).astype(np.float32),
        rng.standard_normal((64, 4)).astype(np.float32),
        rng.standard_normal((4,)).astype(np.float32),
        rng.standard_normal((64, 32)).astype(np.float32),
        rng.standard_normal((32,)).astype(np.float32),
        rng.standard_normal((32, 4)).astype(np.float32),
        rng.standard_normal((4,)).astype(np.float32),
    ]
    payload = {"grads": grads, "run_id": "bench-run", "message_id": "msg-0001",
               "version": 42, "kind": "grads"}

    def run():
        safe_dumps(payload)

    return run, 50


def _case_safe_loads():
    from rl_server.transport.serialization import safe_dumps, safe_loads

    rng = np.random.default_rng(13)
    grads = [
        rng.standard_normal((64, 17)).astype(np.float32),
        rng.standard_normal((64,)).astype(np.float32),
        rng.standard_normal((64, 4)).astype(np.float32),
        rng.standard_normal((4,)).astype(np.float32),
        rng.standard_normal((64, 32)).astype(np.float32),
        rng.standard_normal((32,)).astype(np.float32),
        rng.standard_normal((32, 4)).astype(np.float32),
        rng.standard_normal((4,)).astype(np.float32),
    ]
    payload = safe_dumps({"grads": grads, "run_id": "bench-run",
                          "message_id": "msg-0001", "version": 42, "kind": "grads"})

    def run():
        safe_loads(payload)

    return run, 100


def _case_vector_step():
    from rl_server.core.vector_adapter_v3 import VectorTransitionAssembler

    rng = np.random.default_rng(17)
    n_envs, obs_dim = 8, 17
    initial = rng.standard_normal((n_envs, obs_dim)).astype(np.float32)
    assembler = VectorTransitionAssembler(initial, run_id="bench", mode="next_step")
    actions = np.zeros(n_envs, dtype=np.int64)
    rewards = np.zeros(n_envs, dtype=np.float32)
    terminated = np.zeros(n_envs, dtype=bool)
    truncated = np.zeros(n_envs, dtype=bool)

    def run():
        assembler.step(actions, initial, rewards, terminated, truncated)

    return run, 100


def _case_dqn_forward():
    from rl_server.algorithms.dqn.network import DQNGymClassicNet

    torch.manual_seed(19)
    net = DQNGymClassicNet().to("cpu")
    net.eval()
    states = torch.randn(32, 4)

    def run():
        with torch.no_grad():
            net.get_q_values(states)

    return run, 200


def _case_gradient_rejection():
    from rl_server.core.gradient_contract import gradient_batch_rejection
    from rl_server.algorithms.dqn.network import DQNGymClassicNet

    torch.manual_seed(23)
    net = DQNGymClassicNet()
    params = list(net.parameters())
    grads = [np.zeros(tuple(p.shape), dtype=np.float32) for p in params]

    def run():
        gradient_batch_rejection(grads, 5, params, 5, 0)

    return run, 500


def _case_atomic_update():
    from rl_server.algorithms.dqn.network import DQNGymClassicNet
    from rl_server.core.optim import apply_update_atomic, trainable_parameters

    torch.manual_seed(29)
    net = DQNGymClassicNet()
    params = trainable_parameters(net)
    grads = [np.zeros(tuple(p.shape), dtype=np.float32) for p in params]
    version = 0

    def run():
        nonlocal version
        version += 1
        apply_update_atomic(net, version, grads)

    return run, 50


CASES = {
    "trajectory_v3_gae": _case_gae_v3,
    "ppo_gae_tensors": _case_gae_torch,
    "replay_sample_transitions": _case_replay_sample,
    "redis_safe_dumps": _case_safe_dumps,
    "redis_safe_loads": _case_safe_loads,
    "vector_transition_step": _case_vector_step,
    "dqn_policy_forward": _case_dqn_forward,
    "gradient_batch_validation": _case_gradient_rejection,
    "optimizer_atomic_update": _case_atomic_update,
}


def _measure(fn, inner: int, repeats: int) -> dict:
    # Warmup so caches/allocator state are comparable across repeats.
    for _ in range(min(inner, 3)):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            fn()
        elapsed = time.perf_counter() - start
        samples.append(elapsed / inner)
    mean = statistics.mean(samples)
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return {
        "mean_ms": mean * 1e3,
        "median_ms": statistics.median(samples) * 1e3,
        "min_ms": min(samples) * 1e3,
        "max_ms": max(samples) * 1e3,
        "stdev_ms": stdev * 1e3,
        "spread_pct": (stdev / mean * 100.0) if mean else 0.0,
        "samples_ms": [round(value * 1e3, 6) for value in samples],
        "inner_iterations": inner,
        "repeats": repeats,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    if args.repeats < 3:
        parser.error("--repeats must be >= 3")
    selected = [name.strip() for name in args.cases.split(",") if name.strip()] or list(CASES)
    results = {}
    for name in selected:
        fn, inner = CASES[name]()
        results[name] = _measure(fn, inner, args.repeats)
    payload = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join([sys.executable, *sys.argv]),
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_threads": int(torch.get_num_threads()),
        "repeats": args.repeats,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "results": results,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print("\nSummary (mean +/- stdev ms/call):")
    for name, row in results.items():
        print(f"  {name:28s} {row['mean_ms']:9.4f} +/- {row['stdev_ms']:7.4f} ms "
              f"(spread {row['spread_pct']:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
