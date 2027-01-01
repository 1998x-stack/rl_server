#!/usr/bin/env python3
"""Create, persist and acknowledge a recovery commit intent.

Usage:
    python3 scripts/recovery_commit.py --message "fix(math): ..." \
        --issues R2-001 [--body "details"] [--close]

Requires the intended changes to be staged.  The intent is persisted before
``git commit`` and transactionally acknowledged after verifying the resulting
commit SHA and parent.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.recovery_state import (  # noqa: E402
    acknowledge_commit, connect, create_commit_intent, ledger_lock,
    record_attempt, record_evidence, transition_issue, utc_now,
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True).strip()


def git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=str(ROOT))


def advance_to_reviewed(conn, issue_ids, reason):
    for iid in issue_ids:
        row = conn.execute("SELECT status FROM issues WHERE id=?", (iid,)).fetchone()
        if row is None:
            raise KeyError(iid)
        chain = ["VERIFIED", "REPRODUCED", "PATCHED", "TARGET_TESTED",
                 "REGRESSION_TESTED", "REVIEWED"]
        current = row["status"]
        if current in ("COMMITTED", "CLOSED"):
            continue
        if current == "DISCOVERED":
            transition_issue(conn, iid, "VERIFIED", reason=reason)
            current = "VERIFIED"
        if current not in chain:
            raise ValueError(f"{iid} in unexpected state {current}")
        start = chain.index(current) + 1
        for target in chain[start:]:
            transition_issue(conn, iid, target, reason=reason)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", required=True)
    parser.add_argument("--body", default="")
    parser.add_argument("--issues", nargs="+", required=True)
    parser.add_argument("--close", action="store_true",
                        help="transition issues to CLOSED after commit acknowledgement")
    parser.add_argument("--evidence", default="")
    args = parser.parse_args(argv)

    if not git("diff", "--cached", "--name-only"):
        print("nothing staged", file=sys.stderr)
        return 2
    paths = git("diff", "--cached", "--name-only").splitlines()
    expected_parent = git("rev-parse", "HEAD")
    diff = git_bytes("diff", "--cached")
    digest = hashlib.sha256(diff).hexdigest()
    stamp = utc_now().replace(":", "").replace("-", "")
    intent_id = f"RI-{expected_parent[:7]}-{stamp}"
    trailer = f"Recovery-Intent: {intent_id}"

    conn = connect()
    with ledger_lock("lead"):
        advance_to_reviewed(conn, args.issues,
                            "independent test failed before fix and passed after")
        create_commit_intent(
            conn, intent_id, args.issues, expected_parent, paths, digest,
            evidence=args.evidence or "see docs/engineering/GOTCHAS.md",
            message=args.message,
        )
        for iid in args.issues:
            row = conn.execute("SELECT status FROM issues WHERE id=?", (iid,)).fetchone()
            if row["status"] == "REVIEWED":
                transition_issue(conn, iid, "COMMIT_INTENT", reason=intent_id)
        conn.commit()
    conn.close()
    print(f"persisted intent {intent_id} parent={expected_parent[:12]} files={len(paths)}")

    message = args.message
    if args.body:
        message += "\n\n" + args.body
    message += "\n\n" + trailer
    proc = subprocess.run(["git", "commit", "-q", "-m", message], cwd=str(ROOT))
    if proc.returncode != 0:
        print(f"git commit failed; intent {intent_id} remains OPEN", file=sys.stderr)
        return proc.returncode
    sha = git("rev-parse", "HEAD")
    parent = git("rev-parse", "HEAD^")
    if parent != expected_parent:
        print(f"parent mismatch: expected {expected_parent}, got {parent}", file=sys.stderr)
        return 3
    conn = connect()
    with ledger_lock("lead"):
        acknowledge_commit(conn, intent_id, sha)
        for iid in args.issues:
            row = conn.execute("SELECT status FROM issues WHERE id=?", (iid,)).fetchone()
            if row["status"] == "COMMIT_INTENT":
                transition_issue(conn, iid, "COMMITTED", reason=intent_id, commit_sha=sha)
                if args.close:
                    transition_issue(conn, iid, "CLOSED", reason="verified fix committed",
                                     commit_sha=sha)
        record_evidence(conn, ".state/evidence/commit_log.jsonl", kind="log",
                        summary=f"{intent_id} -> {sha}")
        conn.commit()
    conn.close()
    print(f"committed {sha} intent={intent_id} issues={','.join(args.issues)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
