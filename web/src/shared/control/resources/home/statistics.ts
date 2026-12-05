import type {
  HomeAccessKeyRanking,
  HomeGroupRanking,
  HomeModelRanking,
  HomeRange,
  HomeRankings,
  HomeStatisticsDto,
  HomeStatisticsGranularity,
  HomeStatisticsRef,
  HomeStatisticsSummary,
  HomeTrendPoint,
} from './types'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectEpochMilliseconds,
  projectNonNegativeInt64String,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  accessKeyRankingFields,
  dayMilliseconds,
  groupRankingFields,
  hourMilliseconds,
  invalidResponse,
  modelRankingFields,
  projectNonBlankTrimmedString,
  rankingLimit,
  rankingsFields,
  statisticsFields,
  statisticsRefFields,
  summaryFields,
  textEncoder,
  trendPointFields,
} from './base'

export function projectHomeStatisticsSummary(value: unknown): HomeStatisticsSummary {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, summaryFields)
  const result: HomeStatisticsSummary = {
    request_count: projectSafeInteger(record.request_count, { minimum: 0 }),
    success_count: projectSafeInteger(record.success_count, { minimum: 0 }),
    failure_count: projectSafeInteger(record.failure_count, { minimum: 0 }),
    total_tokens: projectSafeInteger(record.total_tokens, { minimum: 0 }),
    input_tokens: projectSafeInteger(record.input_tokens, { minimum: 0 }),
    cache_read_tokens: projectSafeInteger(record.cache_read_tokens, { minimum: 0 }),
    cache_write_unknown_tokens: projectSafeInteger(record.cache_write_unknown_tokens, {
      minimum: 0,
    }),
    estimated_cost_nano_usd: projectNonNegativeInt64String(record.estimated_cost_nano_usd),
    usage_missing_count: projectSafeInteger(record.usage_missing_count, { minimum: 0 }),
    partial_count: projectSafeInteger(record.partial_count, { minimum: 0 }),
    unpriced_request_count: projectSafeInteger(record.unpriced_request_count, {
      minimum: 0,
    }),
    pricing_partial_count: projectSafeInteger(record.pricing_partial_count, { minimum: 0 }),
  }
  if (
    result.success_count > result.request_count ||
    result.failure_count > result.request_count ||
    result.success_count + result.failure_count !== result.request_count ||
    result.cache_read_tokens > result.input_tokens ||
    result.input_tokens > result.total_tokens ||
    result.usage_missing_count > result.request_count ||
    result.partial_count > result.request_count ||
    result.unpriced_request_count > result.request_count ||
    result.pricing_partial_count > result.request_count
  ) {
    invalidResponse()
  }
  return result
}

export function projectStatisticsRef(value: unknown): HomeStatisticsRef {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, statisticsRefFields)
  const id = projectSafeInteger(record.id, { minimum: 0 })
  const deleted = projectBoolean(record.deleted)
  const name = record.name === null ? null : projectNonBlankTrimmedString(record.name)
  if (deleted !== (name === null) || (id === 0 && !deleted)) invalidResponse()
  return { id, name, deleted }
}

export function projectRankingMetrics(
  record: Record<string, unknown>,
): Pick<HomeModelRanking, 'request_count' | 'total_tokens' | 'estimated_cost_nano_usd'> {
  return {
    request_count: projectSafeInteger(record.request_count, { minimum: 0 }),
    total_tokens: projectSafeInteger(record.total_tokens, { minimum: 0 }),
    estimated_cost_nano_usd: projectNonNegativeInt64String(record.estimated_cost_nano_usd),
  }
}

export function projectModelRanking(value: unknown): HomeModelRanking {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, modelRankingFields)
  const model = projectString(record.model, { allowEmpty: true })
  if (model !== model.trim()) invalidResponse()
  return {
    model,
    ...projectRankingMetrics(record),
  }
}

export function projectGroupRanking(value: unknown): HomeGroupRanking {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupRankingFields)
  return {
    group: projectStatisticsRef(record.group),
    ...projectRankingMetrics(record),
  }
}

export function projectAccessKeyRanking(value: unknown): HomeAccessKeyRanking {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, accessKeyRankingFields)
  return {
    access_key: projectStatisticsRef(record.access_key),
    ...projectRankingMetrics(record),
  }
}

export interface RankingMetrics {
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: string
}

export function compareUTF8(left: string, right: string): number {
  const leftBytes = textEncoder.encode(left)
  const rightBytes = textEncoder.encode(right)
  const length = Math.min(leftBytes.length, rightBytes.length)
  for (let index = 0; index < length; index += 1) {
    const difference = leftBytes[index]! - rightBytes[index]!
    if (difference !== 0) return difference
  }
  return leftBytes.length - rightBytes.length
}

export function assertRankingOrder<T extends RankingMetrics>(
  rows: T[],
  compareIdentity: (left: T, right: T) => number,
  identity: (row: T) => string,
  summary: HomeStatisticsSummary,
): void {
  if (rows.length > rankingLimit) invalidResponse()
  const identities = new Set<string>()
  const summaryCost = BigInt(summary.estimated_cost_nano_usd)
  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index]!
    const rowIdentity = identity(row)
    if (
      identities.has(rowIdentity) ||
      row.request_count > summary.request_count ||
      row.total_tokens > summary.total_tokens ||
      BigInt(row.estimated_cost_nano_usd) > summaryCost
    ) {
      invalidResponse()
    }
    identities.add(rowIdentity)

    if (index === 0) continue
    const previous = rows[index - 1]!
    const previousCost = BigInt(previous.estimated_cost_nano_usd)
    const rowCost = BigInt(row.estimated_cost_nano_usd)
    if (
      rowCost > previousCost ||
      (rowCost === previousCost && row.request_count > previous.request_count) ||
      (rowCost === previousCost &&
        row.request_count === previous.request_count &&
        compareIdentity(previous, row) >= 0)
    ) {
      invalidResponse()
    }
  }
}

export function addSafeInteger(left: number, right: number): number {
  const result = left + right
  if (!Number.isSafeInteger(result)) invalidResponse()
  return result
}

export function rangeContract(range: HomeRange): {
  granularity: HomeStatisticsGranularity
  bucketMilliseconds: number
  bucketCount: number
} {
  return range === '24h'
    ? { granularity: 'hour', bucketMilliseconds: hourMilliseconds, bucketCount: 24 }
    : { granularity: 'day', bucketMilliseconds: dayMilliseconds, bucketCount: 30 }
}

export function projectHomeStatistics(
  value: unknown,
  expectedRange?: HomeRange,
): HomeStatisticsDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, statisticsFields)
  const range = projectEnum(record.range, ['24h', '30d'] as const)
  if (expectedRange !== undefined && range !== expectedRange) invalidResponse()
  const contract = rangeContract(range)
  const granularity = projectEnum(record.granularity, ['hour', 'day'] as const)
  if (granularity !== contract.granularity) invalidResponse()

  const fromMS = projectEpochMilliseconds(record.from_ms)
  const toMS = projectEpochMilliseconds(record.to_ms)
  const observedAtMS = projectEpochMilliseconds(record.observed_at_ms)
  if (
    fromMS % contract.bucketMilliseconds !== 0 ||
    toMS % contract.bucketMilliseconds !== 0 ||
    toMS - fromMS !== contract.bucketMilliseconds * contract.bucketCount ||
    observedAtMS < toMS - contract.bucketMilliseconds ||
    observedAtMS >= toMS
  ) {
    invalidResponse()
  }

  const summary = projectHomeStatisticsSummary(record.summary)
  let requestCount = 0
  let failureCount = 0
  let seriesIndex = 0
  const series = projectArray(record.series, (value): HomeTrendPoint => {
    const point = projectRecord(value)
    assertNoSecretLikeFields(point, trendPointFields)
    const bucketStartMS = projectEpochMilliseconds(point.bucket_start_ms)
    const bucketEndMS = projectEpochMilliseconds(point.bucket_end_ms)
    const pointRequestCount = projectSafeInteger(point.request_count, { minimum: 0 })
    const pointFailureCount = projectSafeInteger(point.failure_count, { minimum: 0 })
    if (
      bucketStartMS !== fromMS + seriesIndex * contract.bucketMilliseconds ||
      bucketEndMS !== bucketStartMS + contract.bucketMilliseconds ||
      pointFailureCount > pointRequestCount
    ) {
      invalidResponse()
    }
    seriesIndex += 1
    requestCount = addSafeInteger(requestCount, pointRequestCount)
    failureCount = addSafeInteger(failureCount, pointFailureCount)
    return {
      bucket_start_ms: bucketStartMS,
      bucket_end_ms: bucketEndMS,
      request_count: pointRequestCount,
      failure_count: pointFailureCount,
    }
  })
  if (
    series.length !== contract.bucketCount ||
    requestCount !== summary.request_count ||
    failureCount !== summary.failure_count
  ) {
    invalidResponse()
  }

  const rankingsRecord = projectRecord(record.rankings)
  assertNoSecretLikeFields(rankingsRecord, rankingsFields)
  const rankings: HomeRankings = {
    models: projectArray(rankingsRecord.models, projectModelRanking),
    groups: projectArray(rankingsRecord.groups, projectGroupRanking),
    access_keys: projectArray(rankingsRecord.access_keys, projectAccessKeyRanking),
  }
  assertRankingOrder(
    rankings.models,
    (left, right) => compareUTF8(left.model, right.model),
    (row) => row.model,
    summary,
  )
  assertRankingOrder(
    rankings.groups,
    (left, right) => left.group.id - right.group.id,
    (row) => String(row.group.id),
    summary,
  )
  assertRankingOrder(
    rankings.access_keys,
    (left, right) => left.access_key.id - right.access_key.id,
    (row) => String(row.access_key.id),
    summary,
  )

  return {
    range,
    granularity,
    from_ms: fromMS,
    to_ms: toMS,
    observed_at_ms: observedAtMS,
    summary,
    series,
    rankings,
  }
}

export function createEmptyHomeStatistics(
  range: HomeRange,
  observedAtMS: number = Date.now(),
): HomeStatisticsDto {
  const observed = projectEpochMilliseconds(observedAtMS)
  const contract = rangeContract(range)
  const currentBucketStart = observed - (observed % contract.bucketMilliseconds)
  const toMS = currentBucketStart + contract.bucketMilliseconds
  const fromMS = toMS - contract.bucketMilliseconds * contract.bucketCount
  if (!Number.isSafeInteger(toMS) || fromMS < 0) invalidResponse()
  return {
    range,
    granularity: contract.granularity,
    from_ms: fromMS,
    to_ms: toMS,
    observed_at_ms: observed,
    summary: {
      request_count: 0,
      success_count: 0,
      failure_count: 0,
      total_tokens: 0,
      input_tokens: 0,
      cache_read_tokens: 0,
      cache_write_unknown_tokens: 0,
      estimated_cost_nano_usd: '0',
      usage_missing_count: 0,
      partial_count: 0,
      unpriced_request_count: 0,
      pricing_partial_count: 0,
    },
    series: Array.from({ length: contract.bucketCount }, (_, index) => {
      const bucketStartMS = fromMS + index * contract.bucketMilliseconds
      return {
        bucket_start_ms: bucketStartMS,
        bucket_end_ms: bucketStartMS + contract.bucketMilliseconds,
        request_count: 0,
        failure_count: 0,
      }
    }),
    rankings: { models: [], groups: [], access_keys: [] },
  }
}
