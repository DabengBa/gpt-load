import assert from 'node:assert/strict'
import test from 'node:test'

import {
  normalizeUsageBreakdownSort,
  projectUsageBreakdown,
  projectUsageReport,
} from '../src/shared/control/resources/usage.ts'

function aggregate(overrides: Record<string, number | string> = {}) {
  return {
    request_count: 1,
    success_count: 1,
    failure_count: 0,
    uncached_input_tokens: 0,
    cache_read_tokens: 0,
    cache_write_5m_tokens: 0,
    cache_write_1h_tokens: 0,
    cache_write_unknown_tokens: 0,
    output_tokens: 0,
    total_tokens: 0,
    estimated_cost_nano_usd: '0',
    duration_ms_total: 0,
    duration_sample_count: 0,
    first_response_ms_total: 0,
    first_response_sample_count: 0,
    usage_missing_count: 0,
    partial_count: 0,
    unpriced_request_count: 0,
    pricing_partial_count: 0,
    success_output_tokens: 42,
    success_duration_ms_total: 900,
    success_efficiency_sample_count: 1,
    ...overrides,
  }
}

function breakdown(row: ReturnType<typeof aggregate>) {
  return {
    scope: 'admin',
    rows: [
      {
        ...row,
        model: 'model',
        client_model: null,
        group_id: 1,
        channel_id: 'openai',
        attempt_count: 1,
        attempt_failure_count: 0,
        normal_attempt_count: 1,
        slow_attempt_count: 0,
        faulty_attempt_count: 0,
        history: [],
      },
    ],
    total: aggregate(),
    attempt_total: {
      attempt_count: 1,
      attempt_failure_count: 0,
      normal_attempt_count: 1,
      slow_attempt_count: 0,
      faulty_attempt_count: 0,
    },
    pagination: { page: 1, page_size: 20, total_items: 1, total_pages: 1 },
  }
}

void test('projects row history and rejects invalid counts and fields', () => {
  const fixture = breakdown(aggregate())
  const point = { bucket_start_ms: 0, bucket_end_ms: 3600000, request_count: 1, success_count: 1 }
  fixture.rows[0].history = [point] as never[]
  assert.deepEqual(projectUsageBreakdown(fixture).rows[0]?.history, [point])
  for (const invalid of [
    { ...point, success_count: 2 },
    { ...point, api_key: 'secret' },
  ]) {
    fixture.rows[0].history = [invalid] as never[]
    assert.throws(() => projectUsageBreakdown(fixture))
  }
})

void test('projects legacy rows without history as history-unavailable', () => {
  const fixture = breakdown(aggregate())
  const { history: _history, ...rowWithoutHistory } = fixture.rows[0]
  const result = projectUsageBreakdown({ ...fixture, rows: [rowWithoutHistory] })
  assert.equal('history' in result.rows[0]!, false)
})

void test('projects success-only usage fields from breakdown rows and totals', () => {
  const result = projectUsageBreakdown(breakdown(aggregate()))
  assert.equal(result.rows[0]?.success_output_tokens, 42)
  assert.equal(result.rows[0]?.success_duration_ms_total, 900)
  assert.equal(result.rows[0]?.success_efficiency_sample_count, 1)
  assert.equal(result.total.success_output_tokens, 42)
})

void test('rejects success efficiency sample counts above successful requests', () => {
  assert.throws(() =>
    projectUsageBreakdown(
      breakdown(
        aggregate({
          success_count: 0,
          success_efficiency_sample_count: 1,
        }),
      ),
    ),
  )
})

void test('accepts cache rate and token efficiency as breakdown sort keys', () => {
  assert.equal(normalizeUsageBreakdownSort('cache_rate'), 'cache_rate')
  assert.equal(normalizeUsageBreakdownSort('token_efficiency'), 'token_efficiency')
})

void test('keeps distinct request models sharing an upstream for both scopes', () => {
  for (const scope of ['admin', 'access_key'] as const) {
    const fixture = breakdown(aggregate())
    const first = { ...fixture.rows[0], client_model: 'alias-a' }
    const second = { ...fixture.rows[0], client_model: 'alias-b' }
    const rows =
      scope === 'admin'
        ? [first, second]
        : [first, second].map((row) => {
            const { group_id: _groupId, channel_id: _channelId, ...accessKeyRow } = row
            return accessKeyRow
          })
    const result = projectUsageBreakdown({
      ...fixture,
      scope,
      rows,
      pagination: { ...fixture.pagination, total_items: 2 },
    })
    assert.deepEqual(
      result.rows.map((row) => row.client_model),
      ['alias-a', 'alias-b'],
    )
  }
  assert.equal(projectUsageBreakdown(breakdown(aggregate())).rows[0]?.client_model, null)
})

function usageReport(summary = aggregate()) {
  const distribution = (metric: string) => ({
    dimension: 'model',
    metric,
    items: [
      {
        model: 'model',
        request_count: 1,
        total_tokens: summary.total_tokens,
        estimated_cost_nano_usd: '0',
      },
    ],
    other: null,
  })
  return {
    range: '1h',
    granularity: 'hour',
    bucket_width_ms: 3600000,
    from_ms: 0,
    to_ms: 3600000,
    observed_at_ms: 0,
    summary,
    series: [{ ...summary, bucket_start_ms: 0, bucket_end_ms: 3600000 }],
    distributions: {
      model: {
        requests: distribution('requests'),
        tokens: distribution('tokens'),
        cost: distribution('cost'),
      },
    },
    collection_health: {
      scope: 'current_process',
      dropped_total: 0,
      write_failure_total: 0,
      last_write_failure_at_ms: null,
    },
    breakdown: { ...breakdown(summary), total: summary },
    affinity_comparison: [],
    affinity_detail_retained: true,
  }
}

void test('projects reports with optional thinking tokens in each aggregate', () => {
  for (const thinking of [undefined, 0, 3]) {
    const report = usageReport(
      aggregate({
        output_tokens: 5,
        total_tokens: 5,
        ...(thinking === undefined ? {} : { thinking_tokens: thinking }),
      }),
    )
    const result = projectUsageReport(report)
    for (const item of [
      result.summary,
      result.series[0],
      result.breakdown.total,
      result.breakdown.rows[0],
    ]) {
      assert.equal(item.thinking_tokens, thinking)
      assert.equal(item.total_tokens, 5)
    }
  }
})

void test('rejects thinking tokens above aggregate output tokens', () => {
  const report = usageReport(aggregate({ output_tokens: 5, total_tokens: 5 }))
  assert.throws(() =>
    projectUsageReport({
      ...report,
      series: [{ ...report.series[0], thinking_tokens: 6 }],
    }),
  )
})

void test('report distributions retain strict identity, totals and field validation', () => {
  const report = usageReport()
  assert.equal(projectUsageReport(report).distributions.model.requests.items[0]?.model, 'model')
  const row = report.breakdown.rows[0]
  for (const history of [
    [{ bucket_start_ms: 0, bucket_end_ms: 7200000, request_count: 1, success_count: 1 }],
    [{ bucket_start_ms: 3600000, bucket_end_ms: 7200000, request_count: 1, success_count: 1 }],
    Array(2).fill({
      bucket_start_ms: 0,
      bucket_end_ms: 3600000,
      request_count: 1,
      success_count: 1,
    }),
  ]) {
    assert.throws(() =>
      projectUsageReport({
        ...report,
        breakdown: { ...report.breakdown, rows: [{ ...row, history }] },
      }),
    )
  }
  const requests = report.distributions.model.requests
  for (const invalid of [
    { ...requests, dimension: 'group' },
    { ...requests, items: [requests.items[0], requests.items[0]] },
    { ...requests, items: [{ ...requests.items[0], request_count: 0 }] },
    { ...requests, items: [{ ...requests.items[0], api_key: 'secret' }] },
  ]) {
    assert.throws(() =>
      projectUsageReport({
        ...report,
        distributions: { model: { ...report.distributions.model, requests: invalid } },
      }),
    )
  }
})
