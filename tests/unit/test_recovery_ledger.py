"""Crash-boundary tests for the durable recovery ledger (isolated tmp state)."""

import pytest

from scripts import recovery_state as rs


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    state = tmp_path / ".state"
    monkeypatch.setattr(rs, "STATE_DIR", state)
    monkeypatch.setattr(rs, "DB_PATH", state / "recovery.sqlite3")
    monkeypatch.setattr(rs, "LOCK_DIR", state / "locks")
    monkeypatch.setattr(rs, "LEDGER_LOCK", state / "locks" / "ledger.lock")
    monkeypatch.setattr(rs, "EVIDENCE_DIR", state / "evidence")
    conn = rs.init_db()
    yield conn
    try:
        conn.close()
    except Exception:
        pass


def _closed_reopen():
    return rs.connect()


def test_wal_foreign_keys_and_commit_intent_survives_crash(ledger):
    assert ledger.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert ledger.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    rs.add_issue(ledger, "R2-999", "crash test", "P1", 5, "test", status="DISCOVERED")
    rs.transition_issue(ledger, "R2-999", "VERIFIED")
    rs.create_commit_intent(ledger, "RI-test-1", ["R2-999"], "abc123",
                            ["a.py"], "deadbeef", evidence="log")
    ledger.commit()
    ledger.close()  # simulated crash after persist, before Git commit/ack

    reopened = _closed_reopen()
    row = reopened.execute(
        "SELECT status, expected_parent FROM commit_intents WHERE intent_id='RI-test-1'"
    ).fetchone()
    assert row["status"] == "OPEN" and row["expected_parent"] == "abc123"
    # Reconcile/adopt: ack exactly once; duplicate ack must fail loudly.
    rs.acknowledge_commit(reopened, "RI-test-1", "def456")
    reopened.commit()
    with pytest.raises(ValueError):
        rs.acknowledge_commit(reopened, "RI-test-1", "def456")
    reopened.close()

    reopened = _closed_reopen()
    row = reopened.execute(
        "SELECT status, committed_sha FROM commit_intents WHERE intent_id='RI-test-1'"
    ).fetchone()
    assert row["status"] == "ACKNOWLEDGED" and row["committed_sha"] == "def456"
    reopened.close()


def test_lease_exclusion_and_expiry_takeover(ledger):
    assert rs.acquire_lease(ledger, "gpu", "owner-a", ttl_seconds=60)
    assert not rs.acquire_lease(ledger, "gpu", "owner-b", ttl_seconds=60)
    # Simulate expiry in the authoritative row.
    ledger.execute(
        "UPDATE leases SET expires_at='2000-01-01T00:00:00Z' WHERE name='gpu'"
    )
    assert rs.acquire_lease(ledger, "gpu", "owner-b", ttl_seconds=60)
    rs.release_lease(ledger, "gpu", "owner-b")
    assert rs.acquire_lease(ledger, "gpu", "owner-c", ttl_seconds=60)
    ledger.commit()


def test_state_transition_history_is_durable(ledger):
    rs.add_issue(ledger, "R2-998", "history", "P1", 5, "test", status="DISCOVERED")
    for status in ("VERIFIED", "REPRODUCED", "PATCHED", "TARGET_TESTED",
                   "REGRESSION_TESTED", "REVIEWED", "COMMIT_INTENT", "COMMITTED", "CLOSED"):
        rs.transition_issue(ledger, "R2-998", status)
    ledger.commit()
    ledger.close()
    reopened = _closed_reopen()
    transitions = [r[0] for r in reopened.execute(
        "SELECT to_status FROM state_transitions WHERE issue_id='R2-998' ORDER BY id"
    )]
    assert transitions[-1] == "CLOSED"
    assert len(transitions) == 10
    reopened.close()
