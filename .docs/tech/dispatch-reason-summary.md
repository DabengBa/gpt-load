---
description: "Bounded exhaustion-only dispatch reason summary invariants: trigger scope, check order, truncation, and access-key redaction."
kind: technical
topic: dispatch-observability
id: INV-005
status: active
paths:
  - internal/scheduler/**
  - internal/gateway/**
  - internal/control/request_logs.go
enforcement: fresh-audit
code:
  paths:
    - internal/scheduler/dispatch_summary.go
    - internal/scheduler/scheduler.go
    - internal/gateway/attempts_run.go
    - internal/gateway/attempts_exhausted.go
    - internal/gateway/websocket_dispatch_attempts.go
    - internal/control/request_logs.go
---
# Dispatch Reason Summary Invariants

## Invariants

- `request_logs.dispatch_reason_summary` SHALL be recorded only on exhaustion or
  retry-stop paths (`no_available_candidate`, `schedule_capacity`,
  `retry_budget_exhausted`, `failover_timeout`) and at most once per terminal
  path; normal successful requests MUST leave it empty.
- The summary payload SHALL contain only bounded `ReasonCode` constants,
  integer counts, and an optional `capacity_blocked` boolean (never credential
  IDs, secrets, or group names), and MUST NOT exceed 512 UTF-8 bytes. When
  truncating, encoding keeps highest counts first (tie-breaking alphabetically),
  skips overflowing keys so shorter codes can still fit, and never emits `{}`.
- Pool exclusion checks MUST follow `weightedTierPool` ordering and MUST
  distinguish capacity-skipped entries (`entry_capacity_skipped`) from other
  skipped entries (`entry_skipped`).
- `access_key` principals MUST receive an empty `dispatch_reason_summary` on
  both list and detail endpoints, and the admin UI hides the section when
  `selfScoped` is true.
