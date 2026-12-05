import {
  assertNoSecretLikeFields,
  projectArray,
  projectEnum,
  projectNonNegativeInt64String,
  projectNullableEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  type UsageDistributionAggregateDto,
  type UsageDistributionDimension,
  type UsageDistributionDto,
  type UsageDistributionMetric,
  type UsageReportDto,
} from './contracts'
import { distributionAggregateFields, invalidResponse, projectUsageAggregate } from './aggregates'

export function projectUsageDistributionAggregate(value: unknown): UsageDistributionAggregateDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, distributionAggregateFields)
  return {
    request_count: projectSafeInteger(record.request_count, { minimum: 0 }),
    total_tokens: projectSafeInteger(record.total_tokens, { minimum: 0 }),
    estimated_cost_nano_usd: projectNonNegativeInt64String(record.estimated_cost_nano_usd),
  }
}

export function projectCollectionHealth(value: unknown): UsageReportDto['collection_health'] {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, [
    'scope',
    'dropped_total',
    'write_failure_total',
    'last_write_failure_at_ms',
  ])
  return {
    scope: projectEnum(record.scope, ['current_process', 'access_key'] as const),
    dropped_total: projectSafeInteger(record.dropped_total, { minimum: 0 }),
    write_failure_total: projectSafeInteger(record.write_failure_total, { minimum: 0 }),
    last_write_failure_at_ms: projectNullableEpochMilliseconds(record.last_write_failure_at_ms),
  }
}

export function projectDistribution(
  value: unknown,
  expectedDimension: UsageDistributionDimension,
  expectedMetric: UsageDistributionMetric,
  summaryValue: unknown,
): UsageDistributionDto {
  const distributionRecord = projectRecord(value)
  assertNoSecretLikeFields(distributionRecord, ['dimension', 'metric', 'items', 'other'])
  const distributionDimension = projectEnum(distributionRecord.dimension, [
    'group',
    'model',
    'access_key',
  ] as const)
  const distributionMetric = projectEnum(distributionRecord.metric, [
    'requests',
    'tokens',
    'cost',
  ] as const)
  if (distributionDimension !== expectedDimension || distributionMetric !== expectedMetric) {
    invalidResponse()
  }
  const identities = new Set<string>()
  const distributionItems = projectArray(distributionRecord.items, (value) => {
    const item = projectRecord(value)
    const identityField =
      distributionDimension === 'group'
        ? 'group_id'
        : distributionDimension === 'access_key'
          ? 'access_key_id'
          : 'model'
    assertNoSecretLikeFields(item, [...distributionAggregateFields, identityField])
    const aggregate = projectUsageDistributionAggregate(
      Object.fromEntries(distributionAggregateFields.map((field) => [field, item[field]])),
    )
    if (distributionDimension === 'group') {
      const groupID = projectSafeInteger(item.group_id, { minimum: 1 })
      if (identities.has(String(groupID))) invalidResponse()
      identities.add(String(groupID))
      return { ...aggregate, group_id: groupID }
    }
    if (distributionDimension === 'access_key') {
      const accessKeyID = projectSafeInteger(item.access_key_id, { minimum: 1 })
      if (identities.has(String(accessKeyID))) invalidResponse()
      identities.add(String(accessKeyID))
      return { ...aggregate, access_key_id: accessKeyID }
    }
    const model = projectString(item.model, { allowEmpty: true })
    if (
      new TextEncoder().encode(model).length > 255 ||
      model !== model.trim() ||
      /[\p{Cc}]/u.test(model) ||
      identities.has(model)
    ) {
      invalidResponse()
    }
    identities.add(model)
    return { ...aggregate, model }
  })
  if (distributionItems.length > 5) invalidResponse()
  const distributionOther =
    distributionRecord.other === null
      ? null
      : projectUsageDistributionAggregate(distributionRecord.other)
  const summary = projectUsageAggregate(summaryValue)
  const visibleAndOther = [
    ...distributionItems,
    ...(distributionOther === null ? [] : [distributionOther]),
  ]
  const distributedRequests = visibleAndOther.reduce((total, item) => total + item.request_count, 0)
  const distributedCost = visibleAndOther.reduce(
    (total, item) => total + BigInt(item.estimated_cost_nano_usd),
    0n,
  )
  const distributedTokens = visibleAndOther.reduce((total, item) => total + item.total_tokens, 0)
  const summaryCost = BigInt(summary.estimated_cost_nano_usd)
  // 自动决策费用可能没有回答 Group 归属，因此分组成本只要求不超过总成本。
  const costMatches =
    distributionDimension === 'group'
      ? distributedCost <= summaryCost
      : distributedCost === summaryCost
  if (
    distributedRequests !== summary.request_count ||
    distributedTokens !== summary.total_tokens ||
    !costMatches
  ) {
    invalidResponse()
  }
  return {
    dimension: distributionDimension,
    metric: distributionMetric,
    items: distributionItems,
    other: distributionOther,
  }
}

export function projectDistributionMetricRecord(
  value: unknown,
  dimension: UsageDistributionDimension,
  summaryValue: unknown,
): Record<UsageDistributionMetric, UsageDistributionDto> {
  const metricRecord = projectRecord(value)
  assertNoSecretLikeFields(metricRecord, ['requests', 'tokens', 'cost'])
  return {
    requests: projectDistribution(metricRecord.requests, dimension, 'requests', summaryValue),
    tokens: projectDistribution(metricRecord.tokens, dimension, 'tokens', summaryValue),
    cost: projectDistribution(metricRecord.cost, dimension, 'cost', summaryValue),
  }
}
