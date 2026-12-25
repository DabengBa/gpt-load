import assert from 'node:assert/strict'
import test from 'node:test'

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { projectRequestLogItemRecord } from '../src/shared/control/resources/request-logs/projections.ts'

void test('request log item projection defaults omitted dispatch_reason_summary to empty string', () => {
  const base = {
    request_id: '00000000-0000-4000-8000-000000000001',
    completed_at_ms: 1_700_000_000_000,
    access_key: {
      id: 1,
      name: 'default',
      deleted: false,
    },
    protocol: 'openai-completions',
    operation: 'chat_completion',
    upstream_protocol: null,
    client_model: 'gpt-4o',
    upstream_model: null,
    upstream_reported_model: null,
    model_consistency: 'not_applicable',
    reasoning: null,
    status: 'error',
    status_code: 503,
    stream: false,
    first_response_ms: null,
    duration_ms: 5,
    final_attempt_duration_ms: null,
    attempt_count: 0,
    feedback_status: null,
    feedback_reason: null,
    provider_first_response_ms: null,
    provider_tokens_per_second: null,
    error_code: 'no_available_candidate',
    error_summary: 'No available upstream candidate.',
    affinity_hit: false,
    resolved_affinity_credential_id: 0,
    first_attempt_credential_id: 0,
    affinity_hit_assignment_reached: false,
    continuity_hit: false,
    affinity_source: 'none',
    affinity_state: 'no_signal',
    affinity_key: null,
    affinity_outcome: '',
    affinity_fallback_reason: '',
    retry_stop_reason: '',
    group_id: null,
    channel_id: null,
    credential_id: null,
    credential_name: '',
    route_mode: null,
    usage_state: 'not_applicable',
    cost_state: 'not_applicable',
    pricing_completeness: 'not_applicable',
    pricing_mode: null,
    context_threshold_tokens: null,
    input_tokens: '0',
    cache_read_tokens: '0',
    cache_write_5m_tokens: '0',
    cache_write_1h_tokens: '0',
    cache_write_unknown_tokens: '0',
    output_tokens: '0',
    estimated_cost_nano_usd: '0',
  }
  const omitted = projectRequestLogItemRecord(base)
  assert.equal(omitted.dispatch_reason_summary, '')
  const present = projectRequestLogItemRecord({
    ...base,
    dispatch_reason_summary:
      '{"static":"no_route_target","capacity_blocked":true,"reasons":{"group_disabled":1}}',
  })
  assert.equal(
    present.dispatch_reason_summary,
    '{"static":"no_route_target","capacity_blocked":true,"reasons":{"group_disabled":1}}',
  )
})

void test('log-detail-summary uses schedule_model deep link and exports parseDispatchReasonSummary', () => {
  const summarySource = [
    'log-detail-summary.tsx',
    'log-detail-summary-parts.tsx',
    'log-detail-summary-parser.ts',
  ]
    .map((file) =>
      readFileSync(
        fileURLToPath(new URL(`../src/frontends/astryx/features/logs/${file}`, import.meta.url)),
        'utf8',
      ),
    )
    .join('\n')
  assert.ok(summarySource.includes('export function parseDispatchReasonSummary'))
  assert.ok(summarySource.includes('schedule_model: scheduleModel'))
  assert.ok(!summarySource.includes('external_model: log.client_model'))
})
