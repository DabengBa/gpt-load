import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectEpochMilliseconds,
  projectNonNegativeInt64String,
  projectInt64String,
  projectNullableSafeInteger,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  usageRanges,
  type UsageAffinityComparisonGroupDto,
  type UsageAffinityOutcomeDto,
  type UsageBreakdownDto,
  type UsageReportDto,
  type UsageRange,
} from './contracts'

function projectAffinityOutcome(value: unknown): UsageAffinityOutcomeDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, affinityOutcomeFields)
  const count = (key: (typeof affinityOutcomeFields)[number]) =>
    projectSafeInteger(record[key], { minimum: 0 })
  const nullable = (key: (typeof affinityOutcomeFields)[number]) =>
    projectNullableSafeInteger(record[key], { minimum: 0 })
  return {
    sample_count: count('sample_count'),
    retried_count: count('retried_count'),
    priced_sample_count: count('priced_sample_count'),
    uncached_input_tokens: count('uncached_input_tokens'),
    cache_read_tokens: count('cache_read_tokens'),
    cache_write_5m_tokens: count('cache_write_5m_tokens'),
    cache_write_1h_tokens: count('cache_write_1h_tokens'),
    cache_write_unknown_tokens: count('cache_write_unknown_tokens'),
    output_tokens: count('output_tokens'),
    normalized_input_tokens: count('normalized_input_tokens'),
    estimated_cost_nano_usd: projectNonNegativeInt64String(record.estimated_cost_nano_usd),
    cache_read_share_basis_points: nullable('cache_read_share_basis_points'),
    request_first_response_sample_count: count('request_first_response_sample_count'),
    request_first_response_label: projectString(record.request_first_response_label, {
      allowEmpty: true,
    }),
    request_first_response_p50_ms: nullable('request_first_response_p50_ms'),
    request_first_response_p95_ms: nullable('request_first_response_p95_ms'),
    final_attempt_first_response_count: count('final_attempt_first_response_count'),
    final_attempt_first_response_label: projectString(record.final_attempt_first_response_label, {
      allowEmpty: true,
    }),
    final_attempt_first_response_p50_ms: nullable('final_attempt_first_response_p50_ms'),
    final_attempt_first_response_p95_ms: nullable('final_attempt_first_response_p95_ms'),
    cache_net_savings_nano_usd:
      record.cache_net_savings_nano_usd === null
        ? null
        : projectInt64String(record.cache_net_savings_nano_usd),
  }
}

function projectAffinityComparisonGroup(value: unknown): UsageAffinityComparisonGroupDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, affinityComparisonGroupFields)
  const nullableBasisPoints = (key: (typeof affinityComparisonGroupFields)[number]) =>
    projectNullableSafeInteger(record[key], { minimum: -10000, maximum: 10000 })
  return {
    client_model: projectString(record.client_model, { allowEmpty: true }),
    channel_id: projectString(record.channel_id, { allowEmpty: true }),
    upstream_model: projectString(record.upstream_model, { allowEmpty: true }),
    protocol: projectString(record.protocol, { allowEmpty: true }),
    operation: projectString(record.operation, { allowEmpty: true }),
    stream: projectBoolean(record.stream),
    hit_count: projectSafeInteger(record.hit_count, { minimum: 0 }),
    miss_count: projectSafeInteger(record.miss_count, { minimum: 0 }),
    fallback_count: projectSafeInteger(record.fallback_count, { minimum: 0 }),
    hit: projectAffinityOutcome(record.hit),
    miss: projectAffinityOutcome(record.miss),
    fallback: projectAffinityOutcome(record.fallback),
    routing_reuse_rate_basis_points: nullableBasisPoints('routing_reuse_rate_basis_points'),
    routing_bypass_rate_basis_points: nullableBasisPoints('routing_bypass_rate_basis_points'),
    cache_read_delta_basis_points: nullableBasisPoints('cache_read_delta_basis_points'),
  }
}
import {
  aggregateFields,
  affinityComparisonGroupFields,
  affinityOutcomeFields,
  invalidResponse,
  projectUsageAggregate,
  reportFields,
  sameUsageAggregate,
  hourMs,
  isUTCAligned,
  usageRangeContract,
} from './aggregates'
import { projectUsageBreakdown } from './breakdown'
import { projectCollectionHealth, projectDistributionMetricRecord } from './distributions'

interface UsageReportWindow {
  range: UsageRange
  granularity: UsageReportDto['granularity']
  bucketWidthMs: number
  rangeFromMS: number
  rangeToMS: number
  observedAtMS: number
}

function projectUsageReportWindow(record: Record<string, unknown>): UsageReportWindow {
  const range = projectEnum(record.range, usageRanges)
  const granularity = projectEnum(record.granularity, ['hour', 'day'] as const)
  const rangeContract = usageRangeContract[range]
  if (granularity !== rangeContract.granularity) invalidResponse()
  const bucketWidthMs = projectSafeInteger(record.bucket_width_ms, { minimum: hourMs })
  if (bucketWidthMs !== rangeContract.bucketWidthMs) invalidResponse()
  const observedAtMS = projectEpochMilliseconds(record.observed_at_ms)
  const rangeFromMS = projectEpochMilliseconds(record.from_ms)
  const rangeToMS = projectEpochMilliseconds(record.to_ms)
  if (
    !isUTCAligned(rangeFromMS, bucketWidthMs) ||
    !isUTCAligned(rangeToMS, bucketWidthMs) ||
    rangeToMS - rangeFromMS !== bucketWidthMs * rangeContract.buckets ||
    observedAtMS < rangeToMS - bucketWidthMs ||
    observedAtMS >= rangeToMS
  ) {
    invalidResponse()
  }
  return { range, granularity, bucketWidthMs, rangeFromMS, rangeToMS, observedAtMS }
}

function projectUsageSeries(value: unknown, window: UsageReportWindow): UsageReportDto['series'] {
  let previousBucketEndMS = window.rangeFromMS
  return projectArray(value, (value) => {
    const item = projectRecord(value)
    assertNoSecretLikeFields(item, [...aggregateFields, 'bucket_start_ms', 'bucket_end_ms'])
    const bucketStartMS = projectEpochMilliseconds(item.bucket_start_ms)
    const bucketEndMS = projectEpochMilliseconds(item.bucket_end_ms)
    if (
      !isUTCAligned(bucketStartMS, window.bucketWidthMs) ||
      !isUTCAligned(bucketEndMS, window.bucketWidthMs) ||
      bucketEndMS - bucketStartMS !== window.bucketWidthMs ||
      bucketStartMS < window.rangeFromMS ||
      bucketEndMS > window.rangeToMS ||
      bucketStartMS < previousBucketEndMS
    ) {
      invalidResponse()
    }
    previousBucketEndMS = bucketEndMS
    return {
      ...projectUsageAggregate(
        Object.fromEntries(aggregateFields.map((field) => [field, item[field]])),
      ),
      bucket_start_ms: bucketStartMS,
      bucket_end_ms: bucketEndMS,
    }
  })
}

function projectUsageDistributions(
  value: unknown,
  summaryValue: unknown,
): UsageReportDto['distributions'] {
  const distributionsRecord = projectRecord(value)
  assertNoSecretLikeFields(distributionsRecord, ['group', 'model', 'access_key'])
  return {
    model: projectDistributionMetricRecord(distributionsRecord.model, 'model', summaryValue),
    ...(Object.prototype.hasOwnProperty.call(distributionsRecord, 'group')
      ? {
          group: projectDistributionMetricRecord(distributionsRecord.group, 'group', summaryValue),
        }
      : {}),
    ...(Object.prototype.hasOwnProperty.call(distributionsRecord, 'access_key')
      ? {
          access_key: projectDistributionMetricRecord(
            distributionsRecord.access_key,
            'access_key',
            summaryValue,
          ),
        }
      : {}),
  }
}

function validateUsageHistory(breakdown: UsageBreakdownDto, window: UsageReportWindow): void {
  for (const row of breakdown.rows) {
    let previousEnd = window.rangeFromMS
    for (const point of row.history ?? []) {
      if (
        point.bucket_start_ms < previousEnd ||
        point.bucket_end_ms > window.rangeToMS ||
        point.bucket_end_ms - point.bucket_start_ms !== window.bucketWidthMs ||
        !isUTCAligned(point.bucket_start_ms, window.bucketWidthMs)
      )
        invalidResponse()
      previousEnd = point.bucket_end_ms
    }
  }
}

export function projectUsageReport(value: unknown): UsageReportDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, reportFields)
  const window = projectUsageReportWindow(record)
  const series = projectUsageSeries(record.series, window)
  const distributions = projectUsageDistributions(record.distributions, record.summary)
  const summary = projectUsageAggregate(record.summary)
  const breakdown = projectUsageBreakdown(record.breakdown)
  if (!sameUsageAggregate(breakdown.total, summary)) invalidResponse()
  validateUsageHistory(breakdown, window)

  return {
    range: window.range,
    granularity: window.granularity,
    bucket_width_ms: window.bucketWidthMs,
    from_ms: window.rangeFromMS,
    to_ms: window.rangeToMS,
    observed_at_ms: window.observedAtMS,
    summary,
    series,
    distributions,
    collection_health: projectCollectionHealth(record.collection_health),
    breakdown,
    affinity_comparison: projectArray(
      record.affinity_comparison,
      projectAffinityComparisonGroup,
    ),
    affinity_detail_retained: projectBoolean(record.affinity_detail_retained),
  }
}
