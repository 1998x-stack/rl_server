"""Validation and accumulation for versioned gradient messages."""
from typing import Optional

import numpy as np


def is_stale(version: Optional[int], current_version: int, max_staleness: int) -> bool:
    """Return whether a message version falls outside the accepted window."""
    return version is not None and version < current_version - max_staleness


def accumulate_gradients(buffer, incoming):
    """Accumulate equally shaped gradient arrays without silent zip truncation."""
    if incoming is None:
        raise ValueError('Gradient payload is None')
    if any(gradient is None for gradient in incoming):
        raise ValueError('Gradient payload contains None')
    if buffer is None:
        return [np.array(gradient, copy=True) for gradient in incoming]
    if len(buffer) != len(incoming):
        raise ValueError(
            f'Gradient count mismatch: expected {len(buffer)}, got {len(incoming)}'
        )
    for index, (target, gradient) in enumerate(zip(buffer, incoming)):
        if np.shape(target) != np.shape(gradient):
            raise ValueError(
                f'Gradient {index} shape mismatch: expected {np.shape(target)}, '
                f'got {np.shape(gradient)}'
            )
        np.add(target, gradient, out=target)
    return buffer


def average_gradients(buffer, count: int):
    """Return an averaged copy of an accumulated gradient buffer."""
    if count <= 0:
        raise ValueError('Gradient count must be positive')
    if buffer is None:
        raise ValueError('Gradient buffer is empty')
    return [gradient / count for gradient in buffer]
