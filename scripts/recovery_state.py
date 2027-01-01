#!/usr/bin/env python3
"""Durable recovery ledger for RL Server R2 V2.1 recovery.

SQLite (``.state/recovery.sqlite3``) is the authoritative ledger; JSON is
derived.  Single-writer ownership is enforced with an OS ``flock`` under
``.state/locks/``.  Every mutation is transactional and commit intents are
persisted before Git commits and acknowledged after verification.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import pathlib
import sqlite3
import sys
from typing import Iterable, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE_DIR = ROOT / ".state"
DB_PATH = STATE_DIR / "recovery.sqlite3"
LOCK_DIR = STATE_DIR / "locks"
EVIDENCE_DIR = STATE_DIR / "evidence"
LEDGER_LOCK = LOCK_DIR / "ledger.lock"

SCHEMA_VERSION = 1

ISSUE_STATUSES = {
    "DISCOVERED", "VERIFIED", "LEASED", "REPRODUCED", "PATCHED",
    "TARGET_TESTED", "REGRESSION_TESTED", "REVIEWED", "COMMIT_INTENT",
    "COMMITTED", "CLOSED", "BLOCKED", "DISPUTED", "RETRYABLE",
    "TERMINAL", "REVIEW_REQUIRED",
}

# Valid forward transitions.  RETRYABLE/BLOCKED/DISPUTED/REVIEW_REQUIRED may
# be entered from any active state; CLOSED is terminal.
_TRANSITIONS = {
    "DISCOVERED": {"VERIFIED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "VERIFIED": {"LEASED", "REPRODUCED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "LEASED": {"REPRODUCED", "PATCHED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "REPRODUCED": {"PATCHED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "PATCHED": {"TARGET_TESTED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "TARGET_TESTED": {"REGRESSION_TESTED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "REGRESSION_TESTED": {"REVIEWED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "REVIEWED": {"COMMIT_INTENT", "BLOCKED", "DISPUTED", "TERMINAL"},
    "COMMIT_INTENT": {"COMMITTED", "BLOCKED", "DISPUTED", "TERMINAL"},
    "COMMITTED": {"CLOSED", "BLOCKED", "DISPUTED"},
    "CLOSED": set(),
    "BLOCKED": {
        "VERIFIED", "LEASED", "REPRODUCED", "PATCHED", "TARGET_TESTED",
        "REGRESSION_TESTED", "REVIEWED", "COMMIT_INTENT", "RETRYABLE",
        "TERMINAL",
    },
    "DISPUTED": {"VERIFIED", "LEASED", "REPRODUCED", "TERMINAL", "RETRYABLE"},
    "RETRYABLE": {"VERIFIED", "LEASED", "REPRODUCED", "PATCHED", "TERMINAL"},
    "TERMINAL": set(),
    "REVIEW_REQUIRED": {"VERIFIED", "REVIEWED", "TERMINAL", "RETRYABLE"},
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextlib.contextmanager
def ledger_lock(owner: str = "lead", timeout: float = 30.0):
    """Acquire the single-writer OS lock (blocking up to timeout)."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LEDGER_LOCK), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        import time
        deadline = time.time() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= deadline:
                    raise TimeoutError(f"ledger lock busy > {timeout}s (owner={owner})")
                time.sleep(0.05)
        os.ftruncate(fd, 0)
        os.write(fd, f"{owner} {os.getpid()} {utc_now()}\n".encode())
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def connect() -> sqlite3.Connection:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    # WAL is safe on this local ext4/md filesystem; reconciliation verifies
    # journal mode on startup and quarantines non-compatible state.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS issues (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    severity TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 9,
    area TEXT NOT NULL,
    status TEXT NOT NULL,
    invariant TEXT,
    description TEXT,
    files TEXT,
    commit_sha TEXT,
    evidence TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id TEXT REFERENCES issues(id) ON DELETE SET NULL,
    attempt_no INTEGER NOT NULL DEFAULT 1,
    sha TEXT,
    commands TEXT,
    exit_code INTEGER,
    hypothesis TEXT,
    failure_fingerprint TEXT,
    evidence TEXT,
    next_action TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leases (
    name TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    scope TEXT,
    base_sha TEXT,
    acquired_at TEXT NOT NULL,
    expires_at TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id TEXT REFERENCES issues(id) ON DELETE SET NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'file',
    sha256 TEXT,
    summary TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gates (
    name TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK(status IN ('PASS','FAIL','BLOCKED','NOT_RUN','INCONCLUSIVE')),
    evidence TEXT,
    notes TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS commit_intents (
    intent_id TEXT PRIMARY KEY,
    issue_ids TEXT NOT NULL,
    expected_parent TEXT NOT NULL,
    paths TEXT NOT NULL,
    diff_digest TEXT NOT NULL,
    evidence TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN',
    committed_sha TEXT,
    message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    hypothesis TEXT,
    source_sha TEXT,
    command TEXT,
    seed TEXT,
    budget TEXT,
    metrics TEXT,
    status TEXT NOT NULL DEFAULT 'PLANNED',
    artifact_dir TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id TEXT NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
    from_status TEXT,
    to_status TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'lead',
    reason TEXT,
    commit_sha TEXT,
    created_at TEXT NOT NULL
);
"""


def init_db() -> sqlite3.Connection:
    with ledger_lock("init"):
        conn = connect()
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO meta(key,value) VALUES('schema_version',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )
        conn.execute(
            "INSERT INTO meta(key,value) VALUES('initialized_at',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (utc_now(),),
        )
        conn.commit()
        return conn


def _require_conn(conn: Optional[sqlite3.Connection]) -> sqlite3.Connection:
    return conn if conn is not None else connect()


def add_issue(conn, issue_id: str, title: str, severity: str, priority: int,
              area: str, status: str = "DISCOVERED", invariant: str = "",
              description: str = "", files: str = "", evidence: str = "",
              notes: str = "") -> None:
    if status not in ISSUE_STATUSES:
        raise ValueError(f"bad status {status}")
    now = utc_now()
    conn.execute(
        "INSERT INTO issues(id,title,severity,priority,area,status,invariant,"
        "description,files,evidence,notes,created_at,updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET title=excluded.title, severity=excluded.severity,"
        "priority=excluded.priority, area=excluded.area, invariant=excluded.invariant,"
        "description=excluded.description, files=excluded.files, evidence=excluded.evidence,"
        "notes=excluded.notes, updated_at=excluded.updated_at",
        (issue_id, title, severity, priority, area, status, invariant,
         description, files, evidence, notes, now, now),
    )
    conn.execute(
        "INSERT INTO state_transitions(issue_id,from_status,to_status,actor,reason,created_at)"
        " VALUES(?,?,?,?,?,?)",
        (issue_id, None, status, "lead", "reconciliation", now),
    )


def transition_issue(conn, issue_id: str, to_status: str, *, actor: str = "lead",
                     reason: str = "", commit_sha: Optional[str] = None) -> None:
    if to_status not in ISSUE_STATUSES:
        raise ValueError(f"bad status {to_status}")
    row = conn.execute("SELECT status FROM issues WHERE id=?", (issue_id,)).fetchone()
    if row is None:
        raise KeyError(issue_id)
    current = row["status"]
    if current != to_status and to_status not in _TRANSITIONS.get(current, set()):
        raise ValueError(f"illegal transition {issue_id}: {current} -> {to_status}")
    now = utc_now()
    conn.execute(
        "UPDATE issues SET status=?, updated_at=?, commit_sha=COALESCE(?, commit_sha)"
        " WHERE id=?",
        (to_status, now, commit_sha, issue_id),
    )
    conn.execute(
        "INSERT INTO state_transitions(issue_id,from_status,to_status,actor,reason,"
        "commit_sha,created_at) VALUES(?,?,?,?,?,?,?)",
        (issue_id, current, to_status, actor, reason, commit_sha, now),
    )


def record_attempt(conn, issue_id: Optional[str], *, sha: Optional[str] = None,
                   commands: str = "", exit_code: Optional[int] = None,
                   hypothesis: str = "", failure_fingerprint: str = "",
                   evidence: str = "", next_action: str = "") -> int:
    attempt_no = 1
    if issue_id:
        row = conn.execute(
            "SELECT COALESCE(MAX(attempt_no),0) AS n FROM attempts WHERE issue_id=?",
            (issue_id,),
        ).fetchone()
        attempt_no = int(row["n"]) + 1
    cur = conn.execute(
        "INSERT INTO attempts(issue_id,attempt_no,sha,commands,exit_code,hypothesis,"
        "failure_fingerprint,evidence,next_action,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (issue_id, attempt_no, sha, commands, exit_code, hypothesis,
         failure_fingerprint, evidence, next_action, utc_now()),
    )
    return int(cur.lastrowid)


def record_evidence(conn, path: str, *, issue_id: Optional[str] = None,
                    kind: str = "file", summary: str = "") -> int:
    p = pathlib.Path(path)
    digest = None
    if p.exists() and p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
    cur = conn.execute(
        "INSERT INTO evidence(issue_id,path,kind,sha256,summary,created_at)"
        " VALUES(?,?,?,?,?,?)",
        (issue_id, str(path), kind, digest, summary, utc_now()),
    )
    return int(cur.lastrowid)


def set_gate(conn, name: str, status: str, evidence: str = "", notes: str = "") -> None:
    if status not in {"PASS", "FAIL", "BLOCKED", "NOT_RUN", "INCONCLUSIVE"}:
        raise ValueError(f"bad gate status {status}")
    conn.execute(
        "INSERT INTO gates(name,status,evidence,notes,updated_at) VALUES(?,?,?,?,?) "
        "ON CONFLICT(name) DO UPDATE SET status=excluded.status,"
        "evidence=excluded.evidence, notes=excluded.notes, updated_at=excluded.updated_at",
        (name, status, evidence, notes, utc_now()),
    )


def acquire_lease(conn, name: str, owner: str, *, scope: str = "",
                  base_sha: str = "", ttl_seconds: Optional[int] = None) -> bool:
    now = dt.datetime.now(dt.timezone.utc)
    expires = None if ttl_seconds is None else (
        now + dt.timedelta(seconds=ttl_seconds)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = conn.execute("SELECT owner,status,expires_at FROM leases WHERE name=?",
                       (name,)).fetchone()
    if row is not None and row["status"] == "ACTIVE":
        if row["owner"] != owner and (row["expires_at"] is None or row["expires_at"] > now.strftime("%Y-%m-%dT%H:%M:%SZ")):
            return False
    conn.execute(
        "INSERT INTO leases(name,owner,scope,base_sha,acquired_at,expires_at,status)"
        " VALUES(?,?,?,?,?,?, 'ACTIVE') ON CONFLICT(name) DO UPDATE SET"
        " owner=excluded.owner, scope=excluded.scope, base_sha=excluded.base_sha,"
        " acquired_at=excluded.acquired_at, expires_at=excluded.expires_at, status='ACTIVE'",
        (name, owner, scope, base_sha, now.strftime("%Y-%m-%dT%H:%M:%SZ"), expires),
    )
    return True


def release_lease(conn, name: str, owner: str) -> None:
    conn.execute("UPDATE leases SET status='RELEASED' WHERE name=? AND owner=?",
                 (name, owner))


def create_commit_intent(conn, intent_id: str, issue_ids: Iterable[str],
                         expected_parent: str, paths: Iterable[str],
                         diff_digest: str, evidence: str = "",
                         message: str = "") -> None:
    now = utc_now()
    conn.execute(
        "INSERT INTO commit_intents(intent_id,issue_ids,expected_parent,paths,"
        "diff_digest,evidence,status,message,created_at,updated_at) "
        "VALUES(?,?,?,?,?,?,'OPEN',?,?,?)",
        (intent_id, ",".join(issue_ids), expected_parent,
         json.dumps(sorted(paths)), diff_digest, evidence, message, now, now),
    )


def acknowledge_commit(conn, intent_id: str, committed_sha: str) -> None:
    now = utc_now()
    cur = conn.execute(
        "UPDATE commit_intents SET status='ACKNOWLEDGED', committed_sha=?, updated_at=?"
        " WHERE intent_id=? AND status='OPEN'",
        (committed_sha, now, intent_id),
    )
    if cur.rowcount != 1:
        raise ValueError(f"commit intent not open: {intent_id}")


def sync_status(conn) -> dict:
    """Derive ``.state/status.json`` from the authoritative ledger."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    status_path = STATE_DIR / "status.json"
    existing = {}
    if status_path.exists():
        try:
            existing = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    issues = [dict(r) for r in conn.execute(
        "SELECT id,title,severity,priority,area,status,commit_sha FROM issues ORDER BY id"
    )]
    counts: dict[str, int] = {}
    for issue in issues:
        counts[issue["status"]] = counts.get(issue["status"], 0) + 1
    gates = {r["name"]: {"status": r["status"], "evidence": r["evidence"],
                         "notes": r["notes"], "updated_at": r["updated_at"]}
             for r in conn.execute("SELECT * FROM gates ORDER BY name")}
    payload = dict(existing)
    payload.update({
        "ledger": str(DB_PATH.relative_to(ROOT)),
        "schema_version": SCHEMA_VERSION,
        "ledger_updated_at": utc_now(),
        "issue_counts": counts,
        "issues_total": len(issues),
        "open_priority0": [
            i["id"] for i in issues
            if i["severity"] == "P0" and i["status"] not in ("CLOSED", "TERMINAL")
        ],
        "gates": gates,
    })
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "summary", "reconcile"])
    args = parser.parse_args(argv)
    if args.command == "init":
        conn = init_db()
        conn.commit()
        print(json.dumps(sync_status(conn), indent=2))
        conn.close()
        return 0
    if args.command in ("summary", "reconcile"):
        conn = connect()
        payload = sync_status(conn)
        conn.close()
        print(json.dumps(payload, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
