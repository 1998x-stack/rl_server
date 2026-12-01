"""Tests for gradient payload validation and staleness policy."""
import numpy as np
import pytest

from rl_server.core.gradients import accumulate_gradients, average_gradients, is_stale


def test_accumulate_gradients_sums_matching_arrays():
    result = accumulate_gradients(None, [np.ones((2,)), np.ones((1,))])
    result = accumulate_gradients(result, [np.ones((2,)), np.ones((1,))])

    assert np.array_equal(result[0], np.full((2,), 2.0))
    assert np.array_equal(result[1], np.full((1,), 2.0))


def test_accumulate_gradients_rejects_count_and_shape_mismatch():
    with pytest.raises(ValueError, match='count mismatch'):
        accumulate_gradients([np.ones((1,))], [np.ones((1,)), np.ones((1,))])
    with pytest.raises(ValueError, match='shape mismatch'):
        accumulate_gradients([np.ones((1,))], [np.ones((2,))])


def test_stale_window_is_inclusive():
    assert is_stale(9, current_version=20, max_staleness=10) is True
    assert is_stale(10, current_version=20, max_staleness=10) is False


def test_average_gradients_normalizes_aggregated_batch():
    averaged = average_gradients([np.array([4.0]), np.array([2.0])], count=2)

    assert np.array_equal(averaged[0], np.array([2.0]))
    assert np.array_equal(averaged[1], np.array([1.0]))
