---
id: feature.observability-diagnostics
type: feature
name: Runtime diagnostics and exhaustion snapshots
related: [feature.request-log-filtering]
---
# Runtime Diagnostics And Exhaustion Snapshots

## ID Explanation

`feature.observability-diagnostics` owns the user-visible contract for home
silent-failure attention rows, the read-only runtime status panel under System
settings, and exhaustion-only dispatch exclusion summaries in request-log
details. Technical bounds live in
[Dispatch Reason Summary](../../tech/dispatch-reason-summary.md).

## Purpose

Single-instance self-hosted operators often run without Prometheus or Grafana.
Surfacing already-collected silent failures, live runtime counters, and
request-time exclusion reasons prevents hidden degradation and unreproducible
503 diagnostics.

## User-Visible Contract

- Administrators see conditional attention rows on Home when quota checkpointing
  is degraded, request logs were dropped or failed to persist/sweep since start,
  debug capture reports an error or sweep failure, or active access keys are
  blocked by cost limits. When none occur, no attention section is rendered.
- Administrators can inspect a read-only Runtime status panel under System
  settings with manual refresh, independent of system-info loading state. It
  shows uptime, gateway traffic, quota reservations and rejections, blocked
  access-key count, request-log pipeline and checkpoint state, SQLite pool
  waits, and debug-capture status.
- In request-log details, administrators see a dispatch exclusion snapshot when
  a request terminated without a usable candidate, hit capacity exhaustion,
  exhausted retry budget, or hit failover timeout. It reflects counts captured
  at request time and offers a link to Dispatch Center using the client model
  when present.
- Access-key principals do not see Home runtime attention rows, System runtime
  status, or dispatch exclusion snapshots.

## Acceptance Workflows

### Diagnose a silent failure without Prometheus

- **Role and purpose:** An administrator checks instance health without an
  external Prometheus stack.
- **Entry and action:** Open Home when checkpoint degradation or dropped log
  counters are non-zero, then follow the attention row link.
- **Expected result:** System settings opens with the Runtime status panel
  showing current cumulative counters since process start.
- **Failure signal:** Silent degradation is hidden when requests still return
  200, or the runtime panel fails to mount when system metadata cannot load.

### Inspect a past no-candidate failure

- **Role and purpose:** An administrator investigates a historical 503 or
  retry-stop failure after live health has recovered.
- **Entry and action:** Open the failing request in Request Logs and follow the
  Dispatch Center link.
- **Expected result:** The drawer displays the bounded exclusion counts recorded
  when the request stopped and navigates to Dispatch Center filtered by the
  client model.
- **Failure signal:** Successful requests carry exclusion summaries, an
  access-key principal sees internal exclusion details, or the Dispatch Center
  link drops the model parameter.

## Boundaries

Runtime counters are cumulative in memory since process start unless otherwise
noted. Dispatch exclusion snapshots are diagnostic summaries only and never
replace debug communication capture or historical usage tables.
