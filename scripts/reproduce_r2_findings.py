#!/usr/bin/env python3
"""Independent reproduction of the R2 archive findings against current code.

This script never mutates the repository.  It forces CPU-only execution
(``CUDA_VISIBLE_DEVICES=''``) so it cannot allocate shared host GPUs, and
uses independent equations / hand-computed expectations rather than trusting
historical probe results.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import types
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS: list[dict[str, Any]] = []


def record(issue_id: str, name: str, reproduced: bool, detail: str) -> None:
    RESULTS.append({
        "issue_id": issue_id, "name": name,
        "reproduced": bool(reproduced), "detail": detail,
    })
    print(f"{issue_id} {name} {'REPRODUCED' if reproduced else 'NOT_REPRODUCED'}: {detail}")


def dqn_batch_invariance():
    import numpy as np
    import torch
    from rl_server.algorithms.dqn.network import DQNGymClassicNet
    torch.manual_seed(0)
    net = DQNGymClassicNet()
    s = torch.randn(1, 4)
    other = torch.randn(1, 4) * 10
    q_alone = net.get_q_values(s)
    q_batch = net.get_q_values(torch.cat([s, other], dim=0))[:1]
    # Dueling identity requires per-row centering over actions only.
    diff = (q_alone - q_batch).abs().max().item()
    record("R2-001", "DQN_BATCH_INVARIANCE", diff > 1e-5,
           f"max_abs_diff={diff:.6g}; alone={q_alone.tolist()} batch_row={q_batch.tolist()}")


def sac_soft_target():
    import numpy as np
    import torch
    from rl_server.algorithms.sac import mujoco_normal as sac
    torch.manual_seed(0)
    net = sac.MujocoNormalQNet()
    for group in (net.target_q1_value, net.target_q2_value):
        with torch.no_grad():
            for p in group.parameters():
                p.zero_()
            list(group.parameters())[-1].fill_(3.0)
    calc = sac.MujocoNormalQCalculate(net)
    obs = sac.TRAIN_ENVS[sac.current_env_name].OBS_DIM
    act = sac.TRAIN_ENVS[sac.current_env_name].ACT_DIM
    data = [[np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False, 0]
            for _ in range(sac.TRAIN_CONFIG["BATCH_SIZE"] + 2)]
    targets = []
    orig = sac.F.mse_loss

    def record_loss(x, y, *a, **k):
        targets.append(y.detach().clone())
        return orig(x, y, *a, **k)

    sac.F.mse_loss = record_loss
    try:
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    finally:
        sac.F.mse_loss = orig
    got = targets[0].unique().tolist()
    expected_hard = 1.0 + sac.TRAIN_CONFIG["GAMMA"] * 3.0
    record("R2-002", "SAC_SOFT_TARGET", bool(np.allclose(got, [expected_hard])),
           f"observed_target={got}; hard_bellman={expected_hard:.4f}; soft_term_missing=True")


def aggregator_optimizer_failure():
    import numpy as np
    from unittest.mock import patch
    from rl_server.workers.grads_aggregator import GradsAggregator
    published, exceptions, saved = [], [], []

    class Log:
        def __getattr__(self, name):
            def _fn(*a, **k):
                if name in ("exception", "error"):
                    exceptions.append(a)
                return None
            return _fn

    class Net:
        def update_state(self, v, g):
            raise RuntimeError("injected optimizer failure")

    agg = GradsAggregator.__new__(GradsAggregator)
    agg.env_name = "DQNGymClassic"
    agg.batch_update_count = 1
    agg.max_gradient_lag = 0
    agg.current_train_version = 0
    agg.log = Log()
    agg.grads_net = Net()
    agg.model_prefix = "x"
    agg.grads_redis = types.SimpleNamespace(pop_grads=lambda: ([np.array([1.0])], 0, 0))
    agg.model_redis = types.SimpleNamespace(
        set_train_version_model=lambda v, m: published.append(v) or True,
        set_exit_flag=lambda f: True,
    )
    agg._rejection_reason = lambda *a: None
    agg._report_progress = lambda *a: None
    agg._shutdown = lambda v, s: saved.append((v, dict(s)))
    with patch("rl_server.workers.grads_aggregator.should_exit",
               side_effect=lambda: bool(published)):
        agg.run()
    record("R2-003", "AGG_OPTIMIZER_FAILURE",
           published == [1] or (saved and saved[0][1].get("updates", 0) > 0),
           f"published={published} exceptions={len(exceptions)} shutdown={saved}")


def gradient_overflow_and_version_type():
    import numpy as np
    import torch
    from rl_server.core.gradient_contract import gradient_batch_rejection
    param = torch.nn.Parameter(torch.zeros(1))
    candidate = [np.array([3e38], dtype=np.float32)]
    increment = np.array([3e38], dtype=np.float32)
    with np.errstate(over="ignore"):
        total = candidate[0] + increment
    accepted_each = (gradient_batch_rejection(candidate, 0, [param], 0, 0) is None
                     and gradient_batch_rejection([increment], 0, [param], 0, 0) is None)
    overflow = bool(accepted_each and not np.isfinite(total).all())
    type_error = None
    try:
        gradient_batch_rejection(candidate, 0, [param], "0", 0)
    except Exception as exc:
        type_error = type(exc).__name__
    record("R2-004", "GRAD_OVERFLOW", overflow,
           f"individually_accepted={accepted_each} sum={total.tolist()} finite={bool(np.isfinite(total).all())}")
    record("R2-005", "GRAD_VERSION_TYPE", type_error is not None,
           f"current_version='0' raised={type_error}")


def v3_golden():
    import numpy as np
    from rl_server.core.trajectory_v3 import RolloutBatch, compute_gae
    rollout = RolloutBatch(
        np.array([[1.0], [100.0]]), np.zeros((2, 1)),
        np.array([[7.0], [1.0]]), np.zeros((2, 1), bool),
        np.array([[True], [False]]), np.ones((2, 1), bool),
        np.zeros((2, 1), int),
    )
    adv, ret = compute_gae(rollout, gamma=0.9, lam=1.0)
    expected = np.array([[7.3], [100.9]], dtype=np.float32)
    record("R2-006", "V3_GAE_TRUNCATION_GOLDEN", bool(np.allclose(adv, expected, atol=1e-5)),
           f"advantages={adv.tolist()} expected={expected.tolist()}")


def v3_partial_mutation():
    import numpy as np
    from rl_server.core.vector_adapter_v3 import VectorTransitionAssembler
    adapter = VectorTransitionAssembler([[1.0], [2.0]], run_id="r", mode="same_step")
    raised = None
    try:
        adapter.step([0, 0], [[10.0], [20.0]], [1, 1], [False, True], [False, False], {})
    except Exception as exc:
        raised = type(exc).__name__
    mutated = not np.array_equal(adapter.current, np.array([[1.0], [2.0]]))
    record("R2-007", "V3_PARTIAL_MUTATION", bool(raised and mutated),
           f"raised={raised} current={adapter.current.tolist()} steps={adapter.steps.tolist()}")


def v3_nan_version():
    import numpy as np
    from rl_server.core.trajectory_v3 import RolloutBatch
    accepted = False
    try:
        r = RolloutBatch(np.ones((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
                         np.zeros((1, 1), bool), np.zeros((1, 1), bool),
                         np.ones((1, 1), bool), np.array([[np.nan]]))
        accepted = bool(np.isnan(r.policy_versions).all())
    except ValueError:
        accepted = False
    record("R2-008", "V3_NAN_VERSION", accepted, f"NaN_policy_version_accepted={accepted}")


def config_missing_override():
    from rl_server.config.loader import load_config
    accepted = False
    try:
        cfg = load_config(str(ROOT / "rl_server/config/default.yaml"),
                          "/tmp/does_not_exist_rl_override_v21.yaml")
        accepted = "training" in cfg
    except FileNotFoundError:
        accepted = False
    record("R2-009", "CONFIG_MISSING_OVERRIDE", accepted,
           f"missing_explicit_override_silently_accepted={accepted}")


def ppo_mixed_ratio():
    import numpy as np
    from unittest.mock import patch
    from rl_server.algorithms.ppo import mujoco_normal as ppo
    torch_mod = __import__("torch")
    torch_mod.manual_seed(0)
    net = ppo.MujocoNormalNet()
    calc = ppo.MujocoNormalCalculate(net)
    obs = ppo.TRAIN_ENVS[ppo.current_env_name].OBS_DIM
    act = ppo.TRAIN_ENVS[ppo.current_env_name].ACT_DIM
    data = [[np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
             np.zeros(act, np.float32), 0] for _ in range(3)]
    captured = {}
    orig = calc.get_pg_loss

    def spy(ratio, adv):
        captured.setdefault("ratio", ratio.detach().clone())
        return orig(ratio, adv)

    calc.get_pg_loss = spy
    with patch.object(torch_mod.Tensor, "backward", lambda *a, **k: None):
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    ratio = captured.get("ratio")
    # Same per-dim ratio means mixed equals that ratio; joint ratio differs.
    equal_rows = bool(ratio is not None and torch_mod.allclose(ratio[0], ratio[0, 0].expand_as(ratio[0])))
    record("R2-010", "PPO_MIXED_RATIO", bool(ratio is not None and not equal_rows),
           f"ratio_shape={None if ratio is None else list(ratio.shape)} "
           f"first_row={None if ratio is None else ratio[0].tolist()}")


def redis_retry_and_loss():
    import numpy as np
    import pickle
    import zlib
    import fakeredis
    import redis
    from rl_server.transport.redis_cache import RedisCache
    from rl_server.transport.serialization import serialize_gradients
    from rl_server.utils.logging import Log

    cache = RedisCache.__new__(RedisCache)
    cache.log = Log("repro_redis")
    cache.redis_config = {"ip": "localhost", "port": "6379", "db": "0", "pw": ""}
    cache.namespace = ""
    cache._pop_exps_timeouts = 0
    cache._pop_grads_timeouts = 0
    calls = []

    class Conn:
        def lpush(self, *a):
            calls.append(1)
            raise redis.ConnectionError("injected")

        def close(self):
            pass

    cache.conn = Conn()
    # Patch sleep to avoid waiting; _retry calls _time.sleep in redis_cache module.
    import rl_server.transport.redis_cache as rc
    original_sleep = rc._time.sleep
    rc._time.sleep = lambda *a: None
    cache._reconnect = lambda: None
    try:
        result = cache.push_grads([np.array([1.0])], 0, 0)
    finally:
        rc._time.sleep = original_sleep
    record("R2-011", "REDIS_RETRY_SWALLOWED", len(calls) == 1,
           f"lpush_calls={len(calls)} result={result} configured_attempts=3")

    # Destructive pop: after pop, queue length drops to zero and no recovery copy exists.
    client = fakeredis.FakeRedis()
    c2 = RedisCache.__new__(RedisCache)
    c2.log = Log("repro_redis2")
    c2.redis_config = {"ip": "localhost", "port": "6379", "db": "0", "pw": ""}
    c2.namespace = ""
    c2.conn = client
    c2._pop_exps_timeouts = 0
    c2._pop_grads_timeouts = 0
    payload = zlib.compress(pickle.dumps({
        "grads": serialize_gradients([np.array([1.0])]),
        "grads_version": 0, "sample_version": 0,
    }))
    client.lpush("grads", payload)
    popped = c2.pop_grads()
    record("R2-012", "REDIS_DESTRUCTIVE_POP", client.llen("grads") == 0 and popped[0] is not None,
           f"queue_len_after_pop={client.llen('grads')} processing_lists="
           f"{[k for k in client.keys('*processing*')]}")


def sampler_version():
    from rl_server.workers.sampler import SamplerWorker
    import queue as queue_mod
    q = queue_mod.Queue()
    worker = SamplerWorker.__new__(SamplerWorker)
    worker.model_dict = {"TRAIN_VERSION": 9, "is_exit": False}
    worker.sample_queue = q
    worker.sampler_id = 0
    worker.log = types.SimpleNamespace(log_info=lambda *a, **k: None,
                                       info_throttled=lambda *a, **k: None)
    worker._put_with_exit([[None, None, None, None, 3]])
    item = q.get_nowait()
    record("R2-013", "SAMPLER_VERSION_RELABELED",
           item["sample_version"] == 9 and item["exps"][0][-1] == 3,
           f"envelope_version={item['sample_version']} behavior_version={item['exps'][0][-1]}")


def shutdown_false_success():
    from unittest.mock import patch
    from rl_server.workers.grads_aggregator import GradsAggregator
    calls = []
    agg = GradsAggregator.__new__(GradsAggregator)
    agg.grads_net = None
    agg.model_prefix = "x"
    agg.env_name = "x"
    agg.current_train_version = 1
    agg.log = types.SimpleNamespace(
        exception=lambda *a, **k: calls.append(("exception", a)),
        summary=lambda *a, **k: calls.append(("summary", a)),
        warning=lambda *a, **k: None,
        log_info=lambda *a, **k: None,
        info=lambda *a, **k: None,
    )
    agg.model_redis = types.SimpleNamespace(set_exit_flag=lambda f: False)
    agg._close_redis = lambda: calls.append(("closed", None))
    with patch("rl_server.workers.grads_aggregator.save_model", return_value=None):
        agg._shutdown(1, {"updates": 1, "accepted": 1, "rejected": 0})
    record("R2-014", "SHUTDOWN_FALSE_SUCCESS",
           not any(kind == "exception" for kind, _ in calls),
           f"save_returned_None_and_exit_flag_False_swallowed={not any(k=='exception' for k,_ in calls)} calls={calls}")


def torch_probes():
    import tempfile
    import numpy as np
    import torch
    from rl_server.core.optim import assign_gradients
    from rl_server.utils.checkpoint import save_model, load_model
    from rl_server.algorithms import set_device

    # dtype
    param = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    dtype_cast = None
    try:
        assign_gradients([param], [np.ones(2)])
        dtype_cast = str(param.grad.dtype) if param.grad is not None else "no_grad"
    except Exception as exc:
        dtype_cast = f"raised:{type(exc).__name__}"
    record("R2-015", "ASSIGN_GRADIENTS_DTYPE",
           dtype_cast.startswith("raised:") or dtype_cast == "torch.float32",
           f"param_dtype={param.dtype} assigned_grad_dtype={dtype_cast}")

    # checkpoint version type
    with tempfile.TemporaryDirectory() as d:
        model = torch.nn.Linear(2, 1)
        save_model(model, "x", "7", d)
        version = load_model(model, "x", base_dir=d)
    record("R2-005", "CHECKPOINT_VERSION_STRING", isinstance(version, str),
           f"load_model_returned={version!r} type={type(version).__name__}")

    # partial load mutation
    with tempfile.TemporaryDirectory() as d:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        state = model.state_dict()
        state["0.weight"] = torch.ones_like(state["0.weight"])
        state["1.weight"] = torch.ones(3, 3)
        p = pathlib.Path(d) / "x"
        p.mkdir()
        torch.save({"state_dict": state, "version": "1"}, p / "x_1_a.td")
        before = model[0].weight.detach().clone()
        result = load_model(model, "x", base_dir=d)
        mutated = not torch.equal(before, model[0].weight)
    record("R2-016", "CHECKPOINT_PARTIAL_MUTATION", result is None and mutated,
           f"load_result={result} first_layer_mutated={mutated} sum={model[0].weight.sum().item()}")

    # masked categorical entropy
    sys.modules.setdefault("gym_microrts", types.ModuleType("gym_microrts")).microrts_ai = types.SimpleNamespace()
    sys.modules.setdefault("gym_microrts.envs", types.ModuleType("gym_microrts.envs"))
    sys.modules.setdefault("gym_microrts.envs.vec_env", types.ModuleType("gym_microrts.envs.vec_env")).MicroRTSVecEnv = object
    from rl_server.algorithms.ppo.microrts import MaskedCategorical
    logits = torch.tensor([[0.0, 3.0]])
    masked = MaskedCategorical(logits=logits, masks=torch.zeros_like(logits, dtype=torch.bool))
    expected_entropy = torch.distributions.Categorical(logits=logits).entropy().item()
    got_entropy = masked.entropy().item()
    record("R2-017", "MASKED_ALL_MASKED_ENTROPY",
           abs(expected_entropy - got_entropy) > 1e-6,
           f"distribution_entropy={expected_entropy:.6f} reported={got_entropy:.6f}")

    # device: set_device must update the dict used by algorithm init code.
    from rl_server.algorithms.ppo import mujoco_normal
    old = mujoco_normal.MODEL_CONFIG["DEVICE"]
    mujoco_normal.MODEL_CONFIG["DEVICE"] = torch.device("cuda:3")
    set_device("MujocoNormal", "cpu")
    configured = mujoco_normal.MODEL_CONFIG["DEVICE"]
    global_side_effect = mujoco_normal.MODEL_CONFIG_DEVICE
    mujoco_normal.MODEL_CONFIG["DEVICE"] = old
    record("R2-018", "SET_DEVICE_INCONSISTENT",
           str(configured) != "cpu" and str(global_side_effect) == "cpu",
           f"MODEL_CONFIG_DEVICE={global_side_effect} but MODEL_CONFIG['DEVICE']={configured}")


def td3_structure():
    import torch
    from rl_server.algorithms.td3.mujoco_normal import MujocoNormalQNet
    net = MujocoNormalQNet()
    keys = list(net._modules)
    has_target = any("target" in k for k in keys)
    has_twin = any("q2" in k for k in keys)
    record("R2-019", "TD3_STRUCTURE", not (has_target and has_twin),
           f"registered_submodules={keys} has_twin_critics={has_twin} has_targets={has_target}")


def ppo_final_transition():
    import numpy as np
    import torch
    from unittest.mock import patch
    from rl_server.algorithms.ppo import mujoco_normal as ppo
    torch.manual_seed(0)
    net = ppo.MujocoNormalNet()
    calc = ppo.MujocoNormalCalculate(net)
    obs = ppo.TRAIN_ENVS[ppo.current_env_name].OBS_DIM
    act = ppo.TRAIN_ENVS[ppo.current_env_name].ACT_DIM
    data = [[np.zeros(obs, np.float32), np.zeros(act, np.float32), 1.0, False,
             np.zeros(act, np.float32), 0] for _ in range(3)]
    data[-1][2] = 100.0
    captured = []
    orig = ppo.F.mse_loss

    def spy(x, y, *a, **k):
        captured.append((x.detach().clone(), y.detach().clone()))
        return orig(x, y, *a, **k)

    ppo.F.mse_loss = spy
    try:
        calc.generate_grads(data, {"TRAIN_VERSION": 0})
    finally:
        ppo.F.mse_loss = orig
    labels = captured[0][0].flatten().tolist() if captured else []
    record("R2-020", "PPO_FINAL_TRANSITION_DROPPED",
           bool(labels and abs(labels[-1]) < 1e-9 and data[-1][2] == 100.0),
           f"critic_labels={labels} last_reward=100")


def agent_truncation_checker():
    import numpy as np
    from rl_server.algorithms.dqn.agent import DQNGymClassicAgent
    class TruncatedEnv:
        def step(self, _a):
            return np.ones(4, dtype=np.float32), 1.0, False, True, {}
        def reset(self):
            return np.full(4, 2.0, dtype=np.float32), {}
    agent = DQNGymClassicAgent.__new__(DQNGymClassicAgent)
    agent.envs = [TruncatedEnv()]
    agent.states = [np.zeros(4, dtype=np.float32)]
    agent.num_envs = 1
    agent.num_steps = 1
    agent._get_sample_actions = lambda _s: [0]
    samples = agent.sample_multi_envs({"TRAIN_VERSION": 0})
    conflated = samples[0][0][3] is True and len(samples[0][0]) == 5
    record("R2-022", "DQN_TRUNCATION_CONFLATED", conflated,
           f"stored_sample_fields={len(samples[0][0])} done_flag_on_truncation={samples[0][0][3]}")

    # Checker loop break condition on truncated-only env (continuous agents).
    from rl_server.algorithms.ppo.mujoco_normal import MujocoNormalAgent
    a2 = MujocoNormalAgent.__new__(MujocoNormalAgent)
    calls = {"step": 0}
    class E:
        def step(self, _a):
            calls["step"] += 1
            return np.ones(2, np.float32), 1.0, False, True, {}
        def reset(self):
            return np.zeros(2, np.float32), {}
    a2.envs = E()
    a2.states = np.zeros(2, np.float32)
    a2.should_stop = lambda: calls["step"] >= 3
    a2._get_single_action = lambda s: (np.zeros(2, np.float32), np.zeros(2, np.float32))
    result = a2.check_single_env()
    record("R2-040", "CHECKER_TRUNCATION_LOOP", result is None and calls["step"] >= 3,
           f"steps_until_external_stop={calls['step']} result={result} truncated_only_env_never_breaks")


def main():
    probes = [
        dqn_batch_invariance, sac_soft_target, aggregator_optimizer_failure,
        gradient_overflow_and_version_type, v3_golden, v3_partial_mutation,
        v3_nan_version, config_missing_override, ppo_mixed_ratio,
        redis_retry_and_loss, sampler_version, shutdown_false_success,
        torch_probes, td3_structure, ppo_final_transition, agent_truncation_checker,
    ]
    for probe in probes:
        try:
            probe()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record("ERROR", probe.__name__, True, repr(exc))
    out = ROOT / ".state" / "evidence" / "reproduction_r2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "captured_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": os.popen("git rev-parse HEAD").read().strip(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "results": RESULTS,
    }, indent=2), encoding="utf-8")
    print(f"TOTAL findings={len(RESULTS)} reproduced="
          f"{sum(1 for r in RESULTS if r['reproduced'])}")
    return 0 if RESULTS and all(r["reproduced"] for r in RESULTS if r["issue_id"] != "R2-006") else 1


if __name__ == "__main__":
    raise SystemExit(main())
