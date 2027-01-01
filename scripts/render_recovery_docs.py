#!/usr/bin/env python3
"""Render docs/engineering/R2_RECOVERY_MATRIX.md from the authoritative ledger."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.recovery_state import connect, sync_status, utc_now

PRIORITY_ORDER = ["mathematics", "atomic-updates", "trajectories", "distributed",
                  "gpu", "config", "observability", "code-quality"]


def main() -> int:
    conn = connect()
    status = sync_status(conn)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM issues ORDER BY id"
    )]
    gates = [dict(r) for r in conn.execute("SELECT * FROM gates ORDER BY name")]
    conn.close()
    lines = [
        "# Recovery Matrix (R2 + V3.0 Release)",
        "",
        f"Derived from authoritative ledger `.state/recovery.sqlite3` at {utc_now()}.",
        "",
        "## Provenance note",
        "",
        "The R2 evidence archive (`docs/RL_Server_R2_Evidence.zip`, git blob SHA",
        "`9121a070f74d1d1d92860d091a06d5c0c9fd420d`) contains 19 confirmed probe findings but",
        "no enumerated R2-001..R2-049 issue file. The matrix below reconciles all 19",
        "archive findings against current code and adds 30 independently discovered source-audit",
        "defects plus 1 validation-discovered defect (R2-050). V3-* rows are the V3.0 release",
        "verification/toolchain/performance/release phase entries; every row carries provenance",
        "in `description` or `evidence`; archive-derived IDs are not silently mixed with new findings.",
        "",
        f"Current status counts: `{status['issue_counts']}`",
        "",
        f"Open P0: `{status['open_priority0']}`",
        "",
        "## Issues (all ledger rows, R2 + V3)",
        "",
        "| ID | Sev | Pri | Area | Status | Title | Files | Commit | Provenance |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        provenance = (row.get("evidence") or row.get("notes") or "").replace("|", "/")
        files = (row.get("files") or "").replace("|", "<br>")
        title = (row.get("title") or "").replace("|", "/")
        lines.append(
            f"| {row['id']} | {row['severity']} | {row['priority']} | {row['area']} | "
            f"{row['status']} | {title} | {files} | {row.get('commit_sha') or '-'} | {provenance} |"
        )
    lines += [
        "",
        "## Gates",
        "",
        "| Gate | Status | Evidence | Notes |",
        "| --- | --- | --- | --- |",
    ]
    for gate in gates:
        lines.append(
            f"| {gate['name']} | {gate['status']} | {gate.get('evidence') or '-'} | "
            f"{(gate.get('notes') or '-').replace('|', '/')} |"
        )
    lines.append("")
    target = ROOT / "docs" / "engineering" / "R2_RECOVERY_MATRIX.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {target} ({len(rows)} issues, {len(gates)} gates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
