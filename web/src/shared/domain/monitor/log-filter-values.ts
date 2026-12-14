import { defaultTimeRange, timeRangeMilliseconds } from '@shared/lib/time'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'

export interface LogFilterDraft {
  from: string
  to: string
  group_id: string
  channel_id: string
  credential_id: string
  status: string
  client_model: string
  upstream_model: string
  model_consistency: string
  access_key_id: string
  request_id: string
  protocol: string
  operation: string
  stream: string
  final_status_code: string
  usage_state: string
  cost_state: string
  pricing_completeness: string
  cache_present: string
  attempt_status_code: string
  failure_category: string
  error_code: string
  retry_state: string
  retry_count_min: string
  retry_count_max: string
  first_response_min_ms: string
  first_response_max_ms: string
  duration_min_ms: string
  duration_max_ms: string
  input_tokens_min: string
  input_tokens_max: string
  output_tokens_min: string
  output_tokens_max: string
  cost_min_usd: string
  cost_max_usd: string
  affinity_key: string
  affinity_outcome: string
}

export type LogFilterErrors = Partial<Record<keyof LogFilterDraft, string>>

export const requestLogStatuses = ['success', 'error', 'incomplete', 'canceled'] as const
export const requestLogUsageStates = ['complete', 'partial', 'missing', 'not_applicable'] as const
export const requestLogCostStates = ['priced', 'unpriced', 'not_applicable'] as const
export const requestLogPricingCompleteness = [
  'complete',
  'partial',
  'unavailable',
  'not_applicable',
] as const
export const requestLogFailureCategories = [
  'ok',
  'rate_limited',
  'model_unavailable',
  'invalid_key',
  'billing',
  'upstream_host_error',
  'client_error',
  'conversion_unsupported',
  'downstream_cancel',
  'authentication_required',
  'ambiguous',
] as const
export const requestLogRetryStates = ['retried', 'not_retried'] as const
export const requestLogAffinityOutcomes = [
  'hit',
  'miss',
  'fallback',
  'none',
  'disabled',
  'unavailable',
] as const
export const requestLogModelConsistencies = ['match', 'mismatch', 'unknown'] as const

export const requestIDPattern =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
export const channelIDPattern = /^[a-z][a-z0-9_]{0,99}$/u
export const canonicalNonNegativeInteger = /^(?:0|[1-9]\d*)$/

export function defaultRange(): Pick<RequestLogFilters, 'from_ms' | 'to_ms'> {
  const now = Math.floor(Date.now() / 1000) * 1000
  return {
    from_ms: Math.max(0, now - timeRangeMilliseconds[defaultTimeRange]),
    to_ms: now + 24 * 60 * 60 * 1000,
  }
}

export function defaultRequestLogFilters(): RequestLogFilters {
  return { ...defaultRange(), limit: 20 }
}
