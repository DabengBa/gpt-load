import assert from 'node:assert/strict'
import test from 'node:test'

import { projectRequestLogDetail } from '../src/shared/control/resources/request-logs.ts'

const attempt = {
  sequence: 1,
  group_id: 1,
  group_name: 'group',
  channel_id: 'openai',
  credential_id: 1,
  credential_name: 'credential',
  operation: 'chat_completion',
  route_mode: 'native',
  upstream_model: 'model',
  upstream_request_id: null,
  dispatch_state: 'not_sent',
  feedback_status: null,
  feedback_reason: null,
  provider_first_response_ms: null,
  provider_tokens_per_second: null,
  response_started: true,
  upstream_protocol: null,
  reasoning: null,
  status_code: 200,
  duration_ms: 1,
  failure_category: 'ok',
  failure_origin: null,
  failure_scope: null,
  retry_directive: null,
  effect: null,
  rule_id: null,
  action: 'terminate',
  will_retry: false,
  error_code: '',
  error_summary: '',
  committed: true,
  pricing_receipt: null,
}

function legacyDetail(extra: Record<string, unknown> = {}) {
  return {
    request_id: 'aaaaaaaa-1111-4111-8111-111111111111',
    completed_at_ms: 1,
    access_key: { id: 1, name: 'key', deleted: false },
    protocol: 'openai-completions',
    operation: null,
    upstream_protocol: null,
    client_model: 'model',
    upstream_model: 'model',
    upstream_reported_model: 'model',
    feedback_status: null,
    feedback_reason: null,
    provider_first_response_ms: null,
    provider_tokens_per_second: null,
    model_consistency: 'match',
    reasoning: null,
    status: 'success',
    status_code: 200,
    stream: false,
    first_response_ms: null,
    duration_ms: 1,
    final_attempt_duration_ms: 1,
    attempt_count: 1,
    error_code: '',
    error_summary: '',
    affinity_hit: false,
    resolved_affinity_credential_id: 0,
    first_attempt_credential_id: 0,
    affinity_hit_assignment_reached: false,
    continuity_hit: false,
    affinity_source: 'none',
    affinity_state: 'no_signal',
    affinity_key: null,
    group_id: 1,
    channel_id: 'openai',
    credential_id: 1,
    credential_name: 'credential',
    route_mode: 'native',
    usage_state: 'complete',
    cost_state: 'priced',
    pricing_completeness: 'complete',
    pricing_mode: 'standard',
    context_threshold_tokens: null,
    input_tokens: '10',
    cache_read_tokens: '0',
    cache_write_5m_tokens: '0',
    cache_write_1h_tokens: '0',
    cache_write_unknown_tokens: '0',
    output_tokens: '0',
    estimated_cost_nano_usd: '10',
    attempts: [{ ...attempt }],
    ...extra,
  }
}

void test('accepts historical request logs without affinity outcome fields', () => {
  const projected = projectRequestLogDetail(legacyDetail())
  assert.equal(projected.affinity_outcome, 'none')
  assert.equal(projected.affinity_fallback_reason, 'none')
  assert.equal(projected.retry_stop_reason, 'none')
})

void test('accepts historical request logs with blank affinity outcome fields', () => {
  const projected = projectRequestLogDetail(
    legacyDetail({
      affinity_outcome: '',
      affinity_fallback_reason: '',
      retry_stop_reason: '',
    }),
  )
  assert.equal(projected.affinity_outcome, 'none')
  assert.equal(projected.affinity_fallback_reason, 'none')
  assert.equal(projected.retry_stop_reason, 'none')
})

void test('accepts modern fallback reason vocabulary', () => {
  const projected = projectRequestLogDetail(
    legacyDetail({
      affinity_outcome: 'fallback',
      affinity_fallback_reason: 'capacity',
      retry_stop_reason: 'retry_budget_exhausted',
    }),
  )
  assert.equal(projected.affinity_outcome, 'fallback')
  assert.equal(projected.affinity_fallback_reason, 'capacity')
  assert.equal(projected.retry_stop_reason, 'retry_budget_exhausted')
})

void test('rejects unknown, non-blank historical values', () => {
  assert.throws(() =>
    projectRequestLogDetail(legacyDetail({ affinity_fallback_reason: 'legacy_unknown' })),
  )
})
