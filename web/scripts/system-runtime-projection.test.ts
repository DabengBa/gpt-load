import assert from 'node:assert/strict'
import test from 'node:test'

import { projectSystemRuntime } from '../src/shared/control/resources/system-runtime.ts'
import { InvalidResponseError } from '../src/shared/http/errors.ts'

function validPayload() {
  return {
    observed_at_ms: 1_700_000_000_000,
    uptime_seconds: 120,
    blocked_access_keys_count: 1,
    gateway: {
      in_flight: 2,
      active_sse: 1,
      active_websocket: 0,
      upstream_calls_total: 10,
      upstream_retries_total: 3,
    },
    access_quota: {
      in_flight: 2,
      reserved_requests: 1,
      reserved_nano_usd: 500_000,
      concurrency_rejected_total: 0,
      budget_rejected_total: 1,
      overflow_fault_total: 0,
    },
    sqlite: {
      wait_count: 1,
      wait_duration_ms: 5,
      max_open_connections: 4,
      in_use: 1,
    },
    request_log: {
      enqueued_total: 10,
      persisted_total: 10,
      dropped_not_running_total: 0,
      dropped_queue_full_total: 0,
      dropped_stopping_total: 0,
      dropped_persist_failed_total: 0,
      dropped_shutdown_total: 0,
      dropped_total: 0,
      write_failure_total: 0,
      access_quota_checkpoint_write_failure_total: 0,
      access_quota_checkpoint_degraded: false,
      retention_delete_failure_total: 0,
      queue_depth: 0,
      queue_capacity: 100,
      last_write_failure_at_ms: null,
      last_access_quota_checkpoint_write_failure_at_ms: null,
      last_retention_failure_at_ms: null,
    },
    debug_capture: {
      enabled: false,
      running: false,
      retention_seconds: 86400,
      active: 0,
      completed: 0,
      failed: 0,
      sweep_total: 0,
      removed_total: 0,
      sweep_failure_total: 0,
      budget_in_flight_bytes: 0,
      budget_total_bytes: 1024,
      dropped_sessions_total: 0,
      dropped_attempts_total: 0,
      dropped_budget_total: 0,
      dropped_queue_full_total: 0,
      dropped_body_limit_total: 0,
      error: '',
      last_sweep_at_ms: null,
      last_failure_at_ms: null,
    },
  }
}

void test('projectSystemRuntime accepts a valid payload', () => {
  const dto = projectSystemRuntime(validPayload())
  assert.equal(dto.blocked_access_keys_count, 1)
  assert.equal(dto.gateway.upstream_retries_total, 3)
  assert.equal(dto.access_quota.reserved_nano_usd, 500_000)
})

void test('projectSystemRuntime rejects secret-like keys, negative values, and missing nested objects', () => {
  const withSecret = { ...validPayload(), api_key: 'sk-secret' }
  assert.throws(() => projectSystemRuntime(withSecret), InvalidResponseError)

  const negative = validPayload()
  negative.access_quota.reserved_nano_usd = -1
  assert.throws(() => projectSystemRuntime(negative), InvalidResponseError)

  const unsafe = validPayload()
  unsafe.gateway.upstream_calls_total = Number.MAX_SAFE_INTEGER + 1
  assert.throws(() => projectSystemRuntime(unsafe), InvalidResponseError)

  const missingNested: Record<string, unknown> = validPayload()
  delete missingNested.sqlite
  assert.throws(() => projectSystemRuntime(missingNested), InvalidResponseError)
})
