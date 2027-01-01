"""Shared PPO transition parsing and all-transition GAE math.

Transition sample layout (legacy and extended):
  legacy 6 fields: [obs, action, reward, done, log_prob, train_version]
  extended 10 fields: [..., terminated, truncated, next_observation, behavior_version]

Legacy rows lack explicit truncation/next observation; they fall back to the
next row observation and treat an unbootstrappable final row as terminal.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch


def parse_transition_samples(samples: Any) -> dict:
    """Parse PPO/SAC/TD3 experience batches into explicit arrays."""
    if samples is None:
        raise ValueError("samples must not be None")
    rows = list(samples)
    if not rows:
        raise ValueError("samples must not be empty")
    n = len(rows)
    if any(len(row) < 6 for row in rows):
        raise ValueError("transition samples require at least 6 fields")
    states = np.asarray([row[0] for row in rows])
    actions = np.asarray([row[1] for row in rows])
    rewards = np.asarray([row[2] for row in rows], dtype=np.float32)
    legacy_done = np.asarray([bool(row[3]) for row in rows], dtype=bool)
    log_probs = np.asarray([row[4] for row in rows], dtype=np.float32)
    versions = np.asarray([row[5] for row in rows])

    extended = all(len(row) >= 10 for row in rows)
    if extended:
        terminated = np.asarray([bool(row[6]) for row in rows], dtype=bool)
        truncated = np.asarray([bool(row[7]) for row in rows], dtype=bool)
        next_states = np.asarray([row[8] for row in rows])
        behavior_versions = np.asarray([row[9] for row in rows])
        has_next = np.ones(n, dtype=bool)
    else:
        terminated = legacy_done.copy()
        truncated = np.zeros(n, dtype=bool)
        next_states = states.copy()
        if n > 1:
            next_states[:-1] = states[1:]
        behavior_versions = versions
        has_next = np.zeros(n, dtype=bool)
        if n > 1:
            has_next[:-1] = True
        # Legacy final row has no explicit next observation; do not bootstrap it.
        terminated[-1] = True

    if not np.isfinite(rewards).all():
        raise ValueError("non-finite rewards in transition samples")
    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "done": legacy_done,
        "log_probs": log_probs,
        "versions": versions,
        "terminated": terminated,
        "truncated": truncated,
        "next_states": next_states,
        "has_next": has_next,
        "behavior_versions": behavior_versions,
    }


def compute_gae_tensors(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-transition GAE with explicit termination/truncation semantics.

    ``rewards``/``values``/``next_values`` are 1-D ``[T]`` tensors; booleans are
    ``[T]``.  Termination stops bootstrap; truncation bootstraps from the final
    observation while severing GAE propagation into the next episode.
    """
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
        raise ValueError("Invalid gamma/lambda")
    term = terminated.to(torch.bool)
    trunc = truncated.to(torch.bool)
    not_term_mask = ~term
    not_term = not_term_mask.to(values.dtype)
    deltas = rewards.to(values.dtype) + gamma * not_term * next_values - values
    decay = (gamma * lam) * (not_term_mask & ~trunc).to(values.dtype)
    advantages = torch.empty_like(values)
    running = torch.zeros((), dtype=values.dtype, device=values.device)
    for t in range(values.shape[0] - 1, -1, -1):
        running = deltas[t] + decay[t] * running
        advantages[t] = running
    returns = advantages + values
    return advantages, returns


def parse_dqn_samples(samples: Any) -> dict:
    """Parse DQN experience rows with legacy (5-field) or extended (9-field) layout.

    Extended layout:
      [obs, action, reward, done_legacy, train_version,
       terminated, truncated, next_observation, behavior_version]
    """
    rows = list(samples or [])
    if not rows:
        raise ValueError("samples must not be empty")
    if any(len(row) < 5 for row in rows):
        raise ValueError("DQN samples require at least 5 fields")
    states = np.asarray([row[0] for row in rows])
    actions = np.asarray([row[1] for row in rows])
    rewards = np.asarray([row[2] for row in rows], dtype=np.float32)
    done_legacy = np.asarray([bool(row[3]) for row in rows], dtype=bool)
    versions = np.asarray([row[4] for row in rows])
    n = len(rows)
    extended = all(len(row) >= 9 for row in rows)
    if extended:
        terminated = np.asarray([bool(row[5]) for row in rows], dtype=bool)
        truncated = np.asarray([bool(row[6]) for row in rows], dtype=bool)
        next_states = np.asarray([row[7] for row in rows])
        behavior_versions = np.asarray([row[8] for row in rows])
        has_next = np.ones(n, dtype=bool)
    else:
        terminated = done_legacy.copy()
        truncated = np.zeros(n, dtype=bool)
        next_states = states.copy()
        if n > 1:
            next_states[:-1] = states[1:]
        behavior_versions = versions
        has_next = np.zeros(n, dtype=bool)
        if n > 1:
            has_next[:-1] = True
    if not np.isfinite(rewards).all():
        raise ValueError("non-finite rewards in DQN samples")
    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "done": done_legacy,
        "versions": versions,
        "terminated": terminated,
        "truncated": truncated,
        "next_states": next_states,
        "has_next": has_next,
        "behavior_versions": behavior_versions,
    }


def parse_sac_transition_samples(samples: Any) -> dict:
    """Parse SAC replay rows for legacy 5/6-field and extended 10-field layouts.

    Extended layout shares PPO's positional layout (log_prob slot is unused):
      [obs, action, reward, done_legacy, 0.0, version,
       terminated, truncated, next_observation, behavior_version]
    Legacy 6-field test rows may carry an explicit next_state at index 4 when
    its shape matches observations; otherwise consecutive states are used.
    """
    rows = list(samples or [])
    if not rows:
        raise ValueError("samples must not be empty")
    if any(len(row) < 5 for row in rows):
        raise ValueError("SAC samples require at least 5 fields")
    states = np.asarray([row[0] for row in rows])
    actions = np.asarray([row[1] for row in rows])
    rewards = np.asarray([row[2] for row in rows], dtype=np.float32)
    done_legacy = np.asarray([bool(row[3]) for row in rows], dtype=bool)
    n = len(rows)
    extended = all(len(row) >= 10 for row in rows)
    if extended:
        versions = np.asarray([row[5] for row in rows])
        terminated = np.asarray([bool(row[6]) for row in rows], dtype=bool)
        truncated = np.asarray([bool(row[7]) for row in rows], dtype=bool)
        next_states = np.asarray([row[8] for row in rows])
        behavior_versions = np.asarray([row[9] for row in rows])
        has_next = np.ones(n, dtype=bool)
    elif all(len(row) >= 6 for row in rows):
        versions = np.asarray([row[5] for row in rows])
        behavior_versions = versions
        candidate_next = np.asarray([row[4] for row in rows])
        valid_next = (candidate_next.shape == states.shape
                      and candidate_next.shape[1:] == states.shape[1:])
        terminated = done_legacy.copy()
        truncated = np.zeros(n, dtype=bool)
        if valid_next:
            next_states = candidate_next
            has_next = np.ones(n, dtype=bool)
        else:
            next_states = states.copy()
            if n > 1:
                next_states[:-1] = states[1:]
            has_next = np.zeros(n, dtype=bool)
            if n > 1:
                has_next[:-1] = True
            terminated[-1] = True
    else:
        versions = np.asarray([row[4] for row in rows])
        behavior_versions = versions
        terminated = done_legacy.copy()
        truncated = np.zeros(n, dtype=bool)
        next_states = states.copy()
        if n > 1:
            next_states[:-1] = states[1:]
        has_next = np.zeros(n, dtype=bool)
        if n > 1:
            has_next[:-1] = True
        terminated[-1] = True
    if not np.isfinite(rewards).all():
        raise ValueError("non-finite rewards in SAC samples")
    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "done": done_legacy,
        "versions": versions,
        "terminated": terminated,
        "truncated": truncated,
        "next_states": next_states,
        "has_next": has_next,
        "behavior_versions": behavior_versions,
    }


def safe_log_ratio(current_log_prob: torch.Tensor, old_log_prob: torch.Tensor,
                   *, min_log: float = -100.0, max_log: float = 20.0) -> torch.Tensor:
    """Stable exp(new - old) that fails closed on non-finite log-probs."""
    diff = current_log_prob - old_log_prob
    if not bool(torch.isfinite(diff).all()):
        raise FloatingPointError("non-finite log-probability difference in PPO ratio")
    return torch.exp(diff.clamp(min=min_log, max=max_log))
