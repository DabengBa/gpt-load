import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

function source(path: string): string {
  return readFileSync(fileURLToPath(new URL(path, import.meta.url)), 'utf8')
}

const root = '../src/shared/control/resources'

void test('schedule detail DTO projects recovery and effective scheduling fields', () => {
  const types = source(`${root}/model-route-schedule/types.ts`)
  const projection = source(`${root}/model-route-schedule/projection.ts`)
  for (const key of [
    'effective_weight',
    'effective_concurrency_limit',
    'recovery_state',
    'recovery_cycle',
    'recovery_occupancy',
  ]) {
    assert.ok(types.includes(key), `schedule types missing ${key}`)
    assert.ok(projection.includes(key), `schedule projection missing ${key}`)
  }
  const en = source('../src/shared/i18n/locales/en-US/monitor-schedule.ts')
  const zh = source('../src/shared/i18n/locales/zh-CN/monitor-schedule.ts')
  for (const label of ['effectiveWeight', 'effectiveConcurrencyLimit', 'recoveryState']) {
    assert.ok(en.includes(label), `en-US schedule missing ${label}`)
    assert.ok(zh.includes(label), `zh-CN schedule missing ${label}`)
  }
})

void test('request-log filters and contracts project affinity outcome and retry stop fields', () => {
  const filters = source(`${root}/request-log-filters.ts`)
  const contracts = source(`${root}/request-logs/contracts.ts`)
  const projections = source(`${root}/request-logs/projections.ts`)
  for (const key of ['affinity_outcome', 'affinity_fallback_reason', 'retry_stop_reason']) {
    assert.ok(filters.includes(key), `log filters missing ${key}`)
    assert.ok(contracts.includes(key), `log contracts missing ${key}`)
    assert.ok(projections.includes(key), `log projections missing ${key}`)
  }
  assert.ok(
    contracts.includes('dispatch_reason_summary'),
    'log contracts missing dispatch_reason_summary',
  )
  assert.ok(
    projections.includes('dispatch_reason_summary'),
    'log projections missing dispatch_reason_summary',
  )
  for (const locale of ['en-US', 'zh-CN']) {
    const logSource = source(`../src/shared/i18n/locales/${locale}/monitor-logs-after.ts`)
    assert.ok(logSource.includes('affinityOutcome'), `${locale} missing affinityOutcome label`)
    assert.ok(logSource.includes('retryStopReason'), `${locale} missing retryStopReason label`)
    assert.ok(
      logSource.includes('dispatchReasonTitle'),
      `${locale} missing dispatchReasonTitle label`,
    )
  }
})

void test('usage report projects affinity comparison with guarded metrics', () => {
  const contracts = source(`${root}/usage/contracts.ts`)
  const aggregates = source(`${root}/usage/aggregates.ts`)
  const report = source(`${root}/usage/report.ts`)
  for (const key of ['affinity_comparison', 'affinity_detail_retained']) {
    assert.ok(contracts.includes(key), `usage contracts missing ${key}`)
    assert.ok(report.includes(key), `usage report missing ${key}`)
  }
  for (const key of [
    'hit_count',
    'miss_count',
    'fallback_count',
    'request_first_response_sample_count',
    'final_attempt_first_response_sample_count',
    'cache_read_share_basis_points',
  ]) {
    assert.ok(aggregates.includes(key), `usage aggregates missing ${key}`)
  }
  for (const locale of ['en-US', 'zh-CN']) {
    const usage = source(`../src/shared/i18n/locales/${locale}/monitor-usage.ts`)
    assert.ok(usage.includes('affinityTitle'), `${locale} missing affinityTitle`)
    assert.ok(usage.includes('routingReuseRate'), `${locale} missing routingReuseRate`)
    assert.ok(usage.includes('cacheReadRatio'), `${locale} missing cacheReadRatio`)
    assert.ok(usage.includes('firstResponse'), `${locale} missing firstResponse`)
  }
})
