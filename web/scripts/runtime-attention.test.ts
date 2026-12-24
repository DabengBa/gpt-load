import assert from 'node:assert/strict'
import test from 'node:test'

import { collectRuntimeAttentionItems } from '../src/shared/domain/home/attention.ts'
import type { RuntimeHealthDto } from '../src/shared/control/resources/health.ts'

function makeHealth(overrides: Partial<RuntimeHealthDto> = {}): RuntimeHealthDto {
  return {
    observed_at_ms: 1_700_000_000_000,
    version: '2.0.0-test',
    uptime_seconds: 60,
    snapshot_revision: 1,
    stats_window_seconds: 300,
    counts: { credentials: 1, available: 1, cooldown: 0, blacklisted: 0 },
    groups: [],
    cooldown_credentials: [],
    blacklisted_credentials: [],
    blocked_access_keys: [],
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
    ...overrides,
  }
}

void test('collectRuntimeAttentionItems stays empty on healthy snapshot', () => {
  assert.deepEqual(collectRuntimeAttentionItems(null), [])
  assert.deepEqual(collectRuntimeAttentionItems(makeHealth()), [])
})

void test('collectRuntimeAttentionItems surfaces silent failure signals and blocked keys', () => {
  const base = makeHealth()
  const items = collectRuntimeAttentionItems(
    makeHealth({
      request_log: {
        ...base.request_log,
        access_quota_checkpoint_degraded: true,
        access_quota_checkpoint_write_failure_total: 3,
        dropped_total: 5,
        write_failure_total: 2,
        retention_delete_failure_total: 1,
      },
      debug_capture: {
        ...base.debug_capture,
        sweep_failure_total: 4,
      },
      blocked_access_keys: [
        {
          access_key_id: 7,
          name: 'team',
          masked_key: 'sk-***1234',
          recoverable: false,
          next_available_at_ms: null,
          blocking_rules: [
            {
              id: 1,
              kind: 'total',
              limit_usd: '1.00',
              used_usd: '1.00',
              reserved_usd: '0.00',
              remaining_usd: '0.00',
              period_seconds: 0,
              window_started_at_ms: null,
              window_ends_at_ms: null,
              status: 'exhausted',
            },
          ],
        },
      ],
    }),
  )
  assert.deepEqual(items, [
    { kind: 'checkpoint_degraded', tone: 'danger', count: 3 },
    { kind: 'request_log_dropped', tone: 'danger', count: 5 },
    { kind: 'request_log_write_failed', tone: 'danger', count: 3 },
    { kind: 'debug_capture_error', tone: 'warning', count: 4 },
    { kind: 'blocked_access_keys', tone: 'warning', count: 1 },
  ])
})

void test('collectRuntimeAttentionItems reports debug capture error text even with zero sweep failures', () => {
  const base = makeHealth()
  const items = collectRuntimeAttentionItems(
    makeHealth({
      debug_capture: {
        ...base.debug_capture,
        sweep_failure_total: 0,
        error: 'store unavailable',
      },
    }),
  )
  assert.deepEqual(items, [{ kind: 'debug_capture_error', tone: 'warning', count: 0 }])
})
