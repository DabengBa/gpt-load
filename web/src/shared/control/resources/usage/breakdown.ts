import { projectChannelID } from '@shared/control/resources/channels'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectEnum,
  projectEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  type UsageAttemptAggregateDto,
  type UsageBreakdownDto,
  type UsageBreakdownPageSize,
  type UsageBreakdownRowDto,
  type UsageHistoryPointDto,
} from './contracts'
import {
  aggregateFields,
  attemptAggregateFields,
  invalidResponse,
  projectUsageAggregate,
} from './aggregates'

function projectUsageModel(value: unknown): string {
  const model = projectString(value)
  if (
    new TextEncoder().encode(model).length > 255 ||
    model !== model.trim() ||
    /[\p{Cc}]/u.test(model)
  ) {
    invalidResponse()
  }
  return model
}

function expectedUsagePageItems(pagination: UsageBreakdownDto['pagination']): number {
  if (pagination.total_items === 0 || pagination.page > pagination.total_pages) return 0
  if (pagination.page < pagination.total_pages) return pagination.page_size
  const remainder = pagination.total_items % pagination.page_size
  return remainder === 0 ? pagination.page_size : remainder
}

export function projectUsagePagination(value: unknown): UsageBreakdownDto['pagination'] {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['page', 'page_size', 'total_items', 'total_pages'])
  const page = projectSafeInteger(record.page, { minimum: 1 })
  const pageSize = projectSafeInteger(record.page_size, { minimum: 20, maximum: 100 })
  const totalItems = projectSafeInteger(record.total_items, { minimum: 0 })
  const totalPages = projectSafeInteger(record.total_pages, { minimum: 0 })
  if (
    (pageSize !== 20 && pageSize !== 50 && pageSize !== 100) ||
    totalPages !== (totalItems === 0 ? 0 : Math.ceil(totalItems / pageSize))
  ) {
    invalidResponse()
  }
  return {
    page,
    page_size: pageSize as UsageBreakdownPageSize,
    total_items: totalItems,
    total_pages: totalPages,
  }
}

export function projectUsageBreakdown(value: unknown): UsageBreakdownDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['scope', 'rows', 'total', 'attempt_total', 'pagination'])
  const scope = projectEnum(record.scope, ['admin', 'access_key'] as const)
  const total = projectUsageAggregate(record.total)
  const attemptTotal = projectUsageAttemptAggregate(record.attempt_total)
  const pagination = projectUsagePagination(record.pagination)
  const rows = projectArray(record.rows, (value): UsageBreakdownRowDto => {
    const row = projectRecord(value)
    const identityFields =
      scope === 'admin'
        ? ['model', 'client_model', 'group_id', 'channel_id']
        : ['model', 'client_model']
    assertNoSecretLikeFields(row, [
      ...identityFields,
      'history',
      ...aggregateFields,
      ...attemptAggregateFields,
    ])
    const model = projectUsageModel(row.model)
    const client_model = row.client_model === null ? null : projectUsageModel(row.client_model)
    const aggregate = projectUsageAggregate(
      Object.fromEntries(aggregateFields.map((field) => [field, row[field]])),
    )
    const attempts = projectUsageAttemptAggregate(
      Object.fromEntries(attemptAggregateFields.map((field) => [field, row[field]])),
    )

    const history =
      row.history === undefined
        ? undefined
        : projectArray(row.history, (value): UsageHistoryPointDto => {
            const point = projectRecord(value)
            assertNoSecretLikeFields(point, [
              'bucket_start_ms',
              'bucket_end_ms',
              'request_count',
              'success_count',
            ])
            const bucket_start_ms = projectEpochMilliseconds(point.bucket_start_ms)
            const bucket_end_ms = projectEpochMilliseconds(point.bucket_end_ms)
            const request_count = projectSafeInteger(point.request_count, { minimum: 0 })
            const success_count = projectSafeInteger(point.success_count, { minimum: 0 })
            if (bucket_end_ms <= bucket_start_ms || success_count > request_count) invalidResponse()
            return { bucket_start_ms, bucket_end_ms, request_count, success_count }
          })
    if (scope === 'admin') {
      return {
        ...aggregate,
        ...attempts,
        ...(history === undefined ? {} : { history }),
        model,
        client_model,
        group_id: projectSafeInteger(row.group_id, { minimum: 1 }),
        channel_id: projectChannelID(row.channel_id),
      }
    }
    return {
      ...aggregate,
      ...attempts,
      model,
      client_model,
      ...(history === undefined ? {} : { history }),
    }
  })
  const identities = new Set<string>()
  for (const row of rows) {
    const identity = JSON.stringify([
      scope,
      row.model,
      row.client_model,
      row.group_id ?? null,
      row.channel_id ?? null,
    ])
    if (identities.has(identity)) invalidResponse()
    identities.add(identity)
  }
  if (rows.length !== expectedUsagePageItems(pagination)) invalidResponse()
  return { scope, rows, total, attempt_total: attemptTotal, pagination }
}

export function projectUsageAttemptAggregate(value: unknown): UsageAttemptAggregateDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, attemptAggregateFields)
  const attemptCount = projectSafeInteger(record.attempt_count, { minimum: 0 })
  const attemptFailureCount = projectSafeInteger(record.attempt_failure_count, { minimum: 0 })
  const normalAttemptCount = projectSafeInteger(record.normal_attempt_count, { minimum: 0 })
  const slowAttemptCount = projectSafeInteger(record.slow_attempt_count, { minimum: 0 })
  const faultyAttemptCount = projectSafeInteger(record.faulty_attempt_count, { minimum: 0 })
  if (
    attemptFailureCount > attemptCount ||
    BigInt(normalAttemptCount) + BigInt(slowAttemptCount) + BigInt(faultyAttemptCount) >
      BigInt(attemptCount)
  ) {
    invalidResponse()
  }
  return {
    attempt_count: attemptCount,
    attempt_failure_count: attemptFailureCount,
    normal_attempt_count: normalAttemptCount,
    slow_attempt_count: slowAttemptCount,
    faulty_attempt_count: faultyAttemptCount,
  }
}
