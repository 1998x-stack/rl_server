"""Tests for typed inter-process message contracts."""
from rl_server.core.messages import Transition


def test_transition_done_combines_gymnasium_end_reasons():
    terminated = Transition(None, 0, 0.0, True, False, None, 3)
    truncated = Transition(None, 0, 0.0, False, True, None, 3)
    active = Transition(None, 0, 0.0, False, False, None, 3)

    assert terminated.done is True
    assert truncated.done is True
    assert active.done is False


def test_only_true_termination_stops_value_bootstrapping():
    terminated = Transition(None, 0, 0.0, True, False, None, 3)
    truncated = Transition(None, 0, 0.0, False, True, None, 3)

    assert terminated.bootstrap_terminal is True
    assert truncated.bootstrap_terminal is False
