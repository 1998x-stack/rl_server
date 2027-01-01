#!/usr/bin/env python3
"""Preregistered CPU MuJoCo validation harness (E0/E1/E2/E3).

Select the algorithm environment with ``RL_MUJOCO_ENV`` before importing
algorithm modules.  Experiment configs, budgets and failure criteria are
preregistered in ``docs/engineering/MUJOCO_VALIDATION.md`` and each run writes
immutable provenance + raw metrics under ``runs/mujoco/<run_id>/``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    import subprocess
    return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True).strip()


_ALGO_MODULES = {
    "ppo_normal": "rl_server.algorithms.ppo.mujoco_normal",
    "ppo_beta": "rl_server.algorithms.ppo.mujoco_beta",
    "sac": "rl_server.algorithms.sac.mujoco_normal",
    "td3": "rl_server.algorithms.td3.mujoco_normal",
}


def _load_module(algo: str):
    module_path = _ALGO_MODULES.get(algo)
    if module_path is None:
        raise ValueError(f"unknown algo {algo}")
    return importlib.import_module(module_path)


def _env_id(mod, env_name: str) -> str:
    if env_name not in mod.TRAIN_ENVS:
        raise ValueError(f"env {env_name} not supported by module; keys={sorted(mod.TRAIN_ENVS)}")
    return mod.TRAIN_ENVS[env_name].ENV_NAME


def _action_bounds(env) -> tuple[np.ndarray, np.ndarray]:
    from gymnasium.spaces import Box
    space = env.action_space
    if not isinstance(space, Box):
        raise TypeError(f"expected Box action space, got {type(space).__name__}")
    low = np.broadcast_to(np.asarray(space.low, dtype=np.float32), space.shape)
    high = np.broadcast_to(np.asarray(space.high, dtype=np.float32), space.shape)
    return np.array(low), np.array(high)


def run_e0(env_id: str, seed: int) -> dict:
    import gymnasium as gym
    env = gym.make(env_id)
    obs, info = env.reset(seed=seed)
    rng = np.random.RandomState(seed)
    low, high = _action_bounds(env)
    steps = 0
    terminated = truncated = 0
    total = 0.0
    started = time.time()
    for _ in range(100):
        action = np.asarray(rng.uniform(low, high), dtype=np.float32)
        obs, reward, te, tr, info = env.step(action)
        if not np.all(np.isfinite(obs)) or not math.isfinite(float(reward)):
            raise FloatingPointError("non-finite E0 transition")
        steps += 1
        total += float(reward)
        terminated += int(bool(te))
        truncated += int(bool(tr))
        if te or tr:
            obs, info = env.reset()
    elapsed = max(time.time() - started, 1e-9)
    result = {
        "stage": "E0", "env_id": env_id, "seed": seed,
        "obs_shape": list(np.asarray(obs).shape),
        "action_shape": list(low.shape),
        "action_low": float(np.min(low)),
        "action_high": float(np.max(high)),
        "steps": steps, "valid": steps == 100,
        "terminated": terminated, "truncated": truncated,
        "return_100": total, "seconds": elapsed,
        "steps_per_sec": steps / elapsed,
        "reset_info_keys": sorted(info.keys()) if isinstance(info, dict) else None,
    }
    env.close()
    return result


def run_e1(env_id: str, algo: str, env_name: str, seed: int, steps: int = 2000) -> dict:
    import gymnasium as gym
    from rl_server.utils.process import setup_seed
    mod = _load_module(algo)
    setup_seed(seed)
    torch.set_num_threads(1)
    net = mod.MujocoNormalNet() if hasattr(mod, "MujocoNormalNet") else mod.MujocoNormalQNet()
    net.train(False)
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    low, high = _action_bounds(env)
    done_steps = 0
    episodes = 0
    episode_return = 0.0
    returns = []
    terminated = truncated = 0
    started = time.time()
    with torch.no_grad():
        while done_steps < steps:
            state_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            if hasattr(net, "get_check_data"):
                out = net.get_check_data(state_t)
            else:
                out = net(state_t)
            action = out[0] if isinstance(out, tuple) else out
            action_np: np.ndarray = np.asarray(
                action.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
            action_np = np.clip(action_np, low.reshape(-1), high.reshape(-1))
            if not np.all(np.isfinite(action_np)):
                raise FloatingPointError("non-finite E1 action")
            obs, reward, te, tr, _ = env.step(action_np)
            done_steps += 1
            episode_return += float(reward)
            if not np.all(np.isfinite(obs)) or not math.isfinite(float(reward)):
                raise FloatingPointError("non-finite E1 transition")
            if te or tr:
                terminated += int(bool(te))
                truncated += int(bool(tr))
                returns.append(episode_return)
                episode_return = 0.0
                episodes += 1
                obs, _ = env.reset()
    elapsed = max(time.time() - started, 1e-9)
    env.close()
    return {
        "stage": "E1", "env_id": env_id, "algo": algo, "env_name": env_name,
        "seed": seed, "steps": done_steps, "valid": done_steps >= steps,
        "episodes_completed": episodes, "terminated": terminated,
        "truncated": truncated, "completed_returns": returns,
        "seconds": elapsed, "steps_per_sec": done_steps / elapsed,
    }


def _evaluate_policy(net, env_id: str, seeds, max_steps: int = 1000) -> dict:
    import gymnasium as gym
    low_high_env = gym.make(env_id)
    low, high = _action_bounds(low_high_env)
    low_high_env.close()
    returns = []
    lengths = []
    for seed in seeds:
        env = gym.make(env_id)
        obs, _ = env.reset(seed=seed)
        total = 0.0
        steps = 0
        with torch.no_grad():
            while steps < max_steps:
                state_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                action = net(state_t)
                action_np: np.ndarray = np.asarray(
                    action.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
                action_np = np.clip(action_np, low, high)
                if not np.all(np.isfinite(action_np)):
                    raise FloatingPointError("non-finite eval action")
                obs, reward, te, tr, _ = env.step(action_np)
                total += float(reward)
                steps += 1
                if te or tr:
                    break
        env.close()
        returns.append(total)
        lengths.append(steps)
    return {"returns": returns, "lengths": lengths}


def _evaluate_random(env_id: str, seeds, max_steps: int = 1000) -> dict:
    import gymnasium as gym
    env0 = gym.make(env_id)
    low, high = _action_bounds(env0)
    env0.close()
    returns = []
    lengths = []
    for seed in seeds:
        env = gym.make(env_id)
        obs, _ = env.reset(seed=seed)
        rng = np.random.RandomState(seed + 17)
        total = 0.0
        steps = 0
        while steps < max_steps:
            action = rng.uniform(low, high).astype(np.float32)
            obs, reward, te, tr, _ = env.step(action)
            total += float(reward)
            steps += 1
            if te or tr:
                break
        env.close()
        returns.append(total)
        lengths.append(steps)
    return {"returns": returns, "lengths": lengths}


def _summary(values) -> dict:
    vals = [float(v) for v in values]
    mean = statistics.fmean(vals) if vals else float("nan")
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    se = sd / math.sqrt(len(vals)) if vals else float("nan")
    return {
        "n": len(vals), "values": vals, "mean": mean,
        "median": statistics.median(vals) if vals else float("nan"),
        "sd": sd, "se": se,
        "min": min(vals) if vals else float("nan"),
        "max": max(vals) if vals else float("nan"),
    }


def run_train(args) -> dict:
    import gymnasium as gym
    from rl_server.utils.process import setup_seed, derive_worker_seed
    algo_map = {
        "ppo_normal": "MujocoNormalNet", "ppo_beta": "MujocoBetaNet",
    }
    mod = _load_module(args.algo)
    env_id = _env_id(mod, args.env)
    if mod.current_env_name != args.env:
        raise ValueError(f"RL_MUJOCO_ENV selected {mod.current_env_name}, expected {args.env}")
    net_cls_name = algo_map[args.algo]
    net = getattr(mod, net_cls_name)()
    agent_cls = getattr(mod, "MujocoNormalAgent" if args.algo == "ppo_normal" else "MujocoBetaAgent")
    calc_cls = getattr(mod, "MujocoNormalCalculate" if args.algo == "ppo_normal" else "MujocoBetaCalculate")
    if args.num_envs is not None:
        mod.MODEL_CONFIG["NUM_ENVS"] = int(args.num_envs)
    if args.num_steps is not None:
        mod.MODEL_CONFIG["NUM_STEPS"] = int(args.num_steps)
    run_seed = args.seed
    setup_seed(derive_worker_seed("mujoco_train", run_seed, run_seed=run_seed))
    torch.set_num_threads(int(args.torch_threads))
    agent = agent_cls(net, is_checker=False)
    calc = calc_cls(net)
    # Deterministic environment seeds derived from run seed.
    for i, env in enumerate(agent.envs):
        obs, _ = env.reset(seed=run_seed * 1000 + i)
        agent.states[i] = np.asarray(obs, dtype=np.float32)
    eval_seeds = [args.eval_seed_base + i for i in range(args.eval_episodes)]
    pre = _evaluate_policy(net, env_id, eval_seeds, max_steps=args.eval_max_steps)
    random_base = _evaluate_random(env_id, eval_seeds, max_steps=args.eval_max_steps)
    model_dict: dict[str, Any] = {"TRAIN_VERSION": 0, "is_exit": False}
    version = 0
    steps_done = 0
    updates = 0
    history = []
    started = time.time()
    cfg = getattr(mod, "TRAIN_CONFIG", {})
    steps_per_iter = int(mod.MODEL_CONFIG["NUM_ENVS"]) * int(mod.MODEL_CONFIG["NUM_STEPS"])
    target_steps = int(args.steps)
    max_iters = max(1, target_steps // steps_per_iter)
    for it in range(max_iters):
        exp_batches = agent.sample_multi_envs(model_dict)
        if exp_batches is None:
            break
        total_grads: list[Any] | None = None
        grad_count = 0
        metrics: dict[str, Any] = {}
        for traj in exp_batches:
            grads_list, _ = calc.generate_grads(traj, model_dict)
            metrics = dict(model_dict.get("trainer_metrics", {}))
            for grads in grads_list:
                grad_count += 1
                if total_grads is None:
                    total_grads = [None if g is None else np.array(g, dtype=np.float64, copy=True)
                                   for g in grads]
                else:
                    for j, g in enumerate(grads):
                        if g is not None and total_grads[j] is not None:
                            total_grads[j] += np.asarray(g, dtype=np.float64)
        if total_grads is None or grad_count == 0:
            raise RuntimeError("no gradients produced")
        avg_grads: list[Any] = []
        grad_sq = 0.0
        for g in total_grads:
            if g is None:
                avg_grads.append(None)
            else:
                avg = g / grad_count
                if not np.all(np.isfinite(avg)):
                    raise FloatingPointError("non-finite averaged gradient")
                avg_grads.append(avg.astype(np.float32))
                grad_sq += float(np.sum(avg * avg))
        version += 1
        model_dict["TRAIN_VERSION"] = version
        net.update_state(version, avg_grads)
        updates += 1
        steps_done += len(exp_batches) * (len(exp_batches[0]) if exp_batches else 0)
        if not all(bool(np.isfinite(p.detach().cpu().numpy()).all()) for p in net.parameters()):
            raise FloatingPointError("non-finite parameters after update")
        row = {
            "iteration": it + 1, "version": version, "env_steps": steps_done,
            "avg_grad_norm": math.sqrt(grad_sq),
            "policy_loss": metrics.get("policy_loss"),
            "value_loss": metrics.get("value_loss"),
            "entropy": metrics.get("entropy"),
            "gradient_norm": metrics.get("gradient_norm"),
        }
        history.append(row)
        elapsed = time.time() - started
        print(json.dumps({"progress": row, "elapsed_s": round(elapsed, 3)}), flush=True)
    post = _evaluate_policy(net, env_id, eval_seeds, max_steps=args.eval_max_steps)
    elapsed = time.time() - started
    paired = [p - q for p, q in zip(post["returns"], pre["returns"])]
    random_paired = [p - q for p, q in zip(post["returns"], random_base["returns"])]
    result = {
        "stage": args.stage, "run_id": args.run_id,
        "env_id": env_id, "env_name": args.env, "algo": args.algo,
        "seed": run_seed, "version": version, "updates": updates,
        "env_steps": steps_done, "budget_steps": target_steps,
        "steps_per_sec": steps_done / max(elapsed, 1e-9),
        "seconds": elapsed,
        "hyperparameters": {
            "num_envs": int(mod.MODEL_CONFIG["NUM_ENVS"]),
            "num_steps": int(mod.MODEL_CONFIG["NUM_STEPS"]),
            "train_config": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str))},
        },
        "evaluation": {
            "protocol": {"episodes_per_seed": args.eval_episodes,
                         "seeds": eval_seeds, "max_steps": args.eval_max_steps,
                         "policy": "deterministic_mu_clipped_to_action_space"},
            "pre": {**_summary(pre["returns"]), "lengths": pre["lengths"]},
            "post": {**_summary(post["returns"]), "lengths": post["lengths"]},
            "random": {**_summary(random_base["returns"]), "lengths": random_base["lengths"]},
            "paired_post_minus_pre": _summary(paired),
            "paired_post_minus_random": _summary(random_paired),
        },
        "history": history,
        "finite_checks": "passed",
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["E0", "E1", "E2", "E3"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--env", default="Swimmer")
    parser.add_argument("--algo", default="ppo_normal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-seed-base", type=int, default=9001)
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--out-dir", default="runs/mujoco")
    args = parser.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if args.stage == "E0":
        mod = _load_module(args.algo)
        result = run_e0(_env_id(mod, args.env), args.seed)
    elif args.stage == "E1":
        mod = _load_module(args.algo)
        result = run_e1(_env_id(mod, args.env), args.algo, args.env, args.seed, args.steps)
    else:
        result = run_train(args)
    out_dir = ROOT / args.out_dir / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id,
        "stage": args.stage,
        "source_sha": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "command": " ".join([sys.executable, *sys.argv]),
        "rl_mujoco_env": os.environ.get("RL_MUJOCO_ENV"),
        "hardware": {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                     "torch": torch.__version__, "numpy": np.__version__,
                     "torch_threads": args.torch_threads},
        "git_dirty": bool(_git("status", "--porcelain")),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    result_path = out_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    manifest["result_sha256"] = _sha256_file(result_path)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({"stage": args.stage, "run_id": args.run_id,
                      "out_dir": str(out_dir), "summary": {
                          k: result.get(k) for k in
                          ("env_id", "seed", "version", "env_steps", "steps_per_sec",
                           "seconds", "valid", "terminated", "truncated")
                          if k in result}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
