import { InvalidResponseError } from '@shared/http/errors'
import {
  assertNoSecretLikeFields,
  projectNonNegativeInt64String,
  projectRecord,
  projectSafeInteger,
} from '../projector'
import { type UsageAggregateDto, type UsageRange } from './contracts'

export const aggregateFields = [
  'request_count',
  'success_count',
  'failure_count',
  'uncached_input_tokens',
  'cache_read_tokens',
  'cache_write_5m_tokens',
  'cache_write_1h_tokens',
  'cache_write_unknown_tokens',
  'output_tokens',
  'thinking_tokens',
  'total_tokens',
  'estimated_cost_nano_usd',
  'duration_ms_total',
  'duration_sample_count',
  'first_response_ms_total',
  'first_response_sample_count',
  'usage_missing_count',
  'partial_count',
  'unpriced_request_count',
  'pricing_partial_count',
  'success_output_tokens',
  'success_duration_ms_total',
  'success_efficiency_sample_count',
] as const
export const distributionAggregateFields = [
  'request_count',
  'total_tokens',
  'estimated_cost_nano_usd',
] as const
export const reportFields = [
  'range',
  'granularity',
  'bucket_width_ms',
  'from_ms',
  'to_ms',
  'observed_at_ms',
  'summary',
  'series',
  'distributions',
  'collection_health',
  'breakdown',
  'affinity_comparison',
  'affinity_detail_retained',
] as const
export const affinityOutcomeFields = [
  'sample_count',
  'retried_count',
  'priced_sample_count',
  'uncached_input_tokens',
  'cache_read_tokens',
  'cache_write_5m_tokens',
  'cache_write_1h_tokens',
  'cache_write_unknown_tokens',
  'output_tokens',
  'normalized_input_tokens',
  'estimated_cost_nano_usd',
  'cache_read_share_basis_points',
  'request_first_response_sample_count',
  'request_first_response_label',
  'request_first_response_p50_ms',
  'request_first_response_p95_ms',
  'final_attempt_first_response_count',
  'final_attempt_first_response_sample_count',
  'final_attempt_first_response_label',
  'final_attempt_first_response_p50_ms',
  'final_attempt_first_response_p95_ms',
  'cache_net_savings_nano_usd',
] as const
export const affinityComparisonGroupFields = [
  'client_model',
  'channel_id',
  'upstream_model',
  'protocol',
  'operation',
  'stream',
  'hit_count',
  'miss_count',
  'fallback_count',
  'hit',
  'miss',
  'fallback',
  'routing_reuse_rate_basis_points',
  'routing_bypass_rate_basis_points',
  'cache_read_delta_basis_points',
] as const
export const attemptAggregateFields = [
  'attempt_count',
  'attempt_failure_count',
  'normal_attempt_count',
  'slow_attempt_count',
  'faulty_attempt_count',
] as const
export const hourMs = 60 * 60 * 1000
const dayMs = 24 * hourMs
export const usageRangeContract: Record<
  UsageRange,
  { granularity: 'hour' | 'day'; bucketWidthMs: number; buckets: number }
> = {
  '1h': { granularity: 'hour', bucketWidthMs: hourMs, buckets: 1 },
  '24h': { granularity: 'hour', bucketWidthMs: hourMs, buckets: 24 },
  '3d': { granularity: 'hour', bucketWidthMs: 3 * hourMs, buckets: 24 },
  '7d': { granularity: 'hour', bucketWidthMs: 6 * hourMs, buckets: 28 },
  '15d': { granularity: 'hour', bucketWidthMs: 12 * hourMs, buckets: 30 },
  '30d': { granularity: 'day', bucketWidthMs: dayMs, buckets: 30 },
}

export function invalidResponse(): never {
  throw new InvalidResponseError()
}

export function isUTCAligned(timestampValue: number, bucketWidthMs: number): boolean {
  return timestampValue % bucketWidthMs === 0
}

export function projectUsageAggregate(value: unknown): UsageAggregateDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, aggregateFields)
  const result: UsageAggregateDto = {
    request_count: projectSafeInteger(record.request_count, { minimum: 0 }),
    success_count: projectSafeInteger(record.success_count, { minimum: 0 }),
    failure_count: projectSafeInteger(record.failure_count, { minimum: 0 }),
    uncached_input_tokens: projectSafeInteger(record.uncached_input_tokens, { minimum: 0 }),
    cache_read_tokens: projectSafeInteger(record.cache_read_tokens, { minimum: 0 }),
    cache_write_5m_tokens: projectSafeInteger(record.cache_write_5m_tokens, { minimum: 0 }),
    cache_write_1h_tokens: projectSafeInteger(record.cache_write_1h_tokens, { minimum: 0 }),
    cache_write_unknown_tokens: projectSafeInteger(record.cache_write_unknown_tokens, {
      minimum: 0,
    }),
    output_tokens: projectSafeInteger(record.output_tokens, { minimum: 0 }),
    total_tokens: projectSafeInteger(record.total_tokens, { minimum: 0 }),
    estimated_cost_nano_usd: projectNonNegativeInt64String(record.estimated_cost_nano_usd),
    duration_ms_total: projectSafeInteger(record.duration_ms_total, { minimum: 0 }),
    duration_sample_count: projectSafeInteger(record.duration_sample_count, { minimum: 0 }),
    first_response_ms_total: projectSafeInteger(record.first_response_ms_total, { minimum: 0 }),
    first_response_sample_count: projectSafeInteger(record.first_response_sample_count, {
      minimum: 0,
    }),
    usage_missing_count: projectSafeInteger(record.usage_missing_count, { minimum: 0 }),
    partial_count: projectSafeInteger(record.partial_count, { minimum: 0 }),
    unpriced_request_count: projectSafeInteger(record.unpriced_request_count, { minimum: 0 }),
    pricing_partial_count: projectSafeInteger(record.pricing_partial_count, { minimum: 0 }),
    success_output_tokens: projectSafeInteger(record.success_output_tokens, { minimum: 0 }),
    success_duration_ms_total: projectSafeInteger(record.success_duration_ms_total, {
      minimum: 0,
    }),
    success_efficiency_sample_count: projectSafeInteger(record.success_efficiency_sample_count, {
      minimum: 0,
    }),
  }
  if (record.thinking_tokens !== undefined) {
    const thinkingTokens = projectSafeInteger(record.thinking_tokens, { minimum: 0 })
    if (thinkingTokens > result.output_tokens) invalidResponse()
    result.thinking_tokens = thinkingTokens
  }
  validateUsageAggregate(result)
  return result
}

function validateUsageAggregate(result: UsageAggregateDto): void {
  if (
    result.duration_sample_count > result.request_count ||
    result.first_response_sample_count > result.request_count ||
    result.success_count + result.failure_count !== result.request_count ||
    result.total_tokens !==
      result.uncached_input_tokens +
        result.cache_read_tokens +
        result.cache_write_5m_tokens +
        result.cache_write_1h_tokens +
        result.cache_write_unknown_tokens +
        result.output_tokens ||
    result.usage_missing_count > result.request_count ||
    result.partial_count > result.request_count ||
    result.unpriced_request_count > result.request_count ||
    result.pricing_partial_count > result.request_count ||
    result.success_efficiency_sample_count > result.success_count
  ) {
    invalidResponse()
  }
}

export function sameUsageAggregate(left: UsageAggregateDto, right: UsageAggregateDto): boolean {
  return aggregateFields.every((field) => left[field] === right[field])
}
