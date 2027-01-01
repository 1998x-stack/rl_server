# Recovery Gotchas

Entries are deduplicated by root cause. Each entry records stable ID, source
SHA, issue IDs, invariant, reproduction, root cause, rejected hypotheses, fix,
regression test, applicability and reusable principle.

## Template

```text
### GOTCHA-XXX — <short title>
- ID / SHA / Issues:
- Invariant:
- Reproduction:
- Root cause:
- Rejected hypotheses:
- Fix:
- Regression test:
- Applicability:
- Reusable principle:
```

(Entries are appended as fixes are implemented and verified; no entry is
written before its regression test has failed on the defective baseline and
passed on the fix.)
