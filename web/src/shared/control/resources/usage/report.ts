import {
  assertNoSecretLikeFields,
  projectArray,
  projectEnum,
  projectEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
} from '../projector'
import {
  usageRanges,
  type UsageBreakdownDto,
  type UsageReportDto,
  type UsageRange,
} from './contracts'
import {
  aggregateFields,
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
  }
}
