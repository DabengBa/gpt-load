import { keepPreviousData, type QueryFunctionContext } from '@tanstack/query-core'
import type { ApiClient } from '@shared/http/client'
import { InvalidResponseError } from '@shared/http/errors'
import { controlQueryKeys } from '@shared/control/query-keys'
import { normalizeRequestLogFilters, requestLogFilterFields } from './request-log-filters'
import { assertNoSecretLikeFields, projectArray, projectRecord } from './projector'
import {
  projectRequestLogItemRecord,
  projectRequestLogAttempt,
  projectRequestLogFacetsRecord,
} from './request-logs/projections'
import { requestIDPattern } from './request-logs/validation'
import { projectNonBlankString } from './request-logs/common'
import type {
  RequestLogItemDto,
  RequestLogDetailDto,
  RequestLogFacetsDto,
  RequestLogFilters,
  RequestLogPageDto,
} from './request-logs/contracts'
export type * from './request-logs/contracts'

export type {
  RequestLogAffinitySource,
  RequestLogAffinityState,
  RequestLogStatus,
  RequestLogModelConsistency,
  RequestLogAction,
  RequestLogFailureOrigin,
  RequestLogFailureScope,
  RequestLogRetryDirective,
  RequestLogEffect,
  RequestLogUsageState,
  RequestLogCostState,
  RequestLogFeedbackStatus,
  RequestLogFeedbackReason,
  RequestLogPricingCompleteness,
  RequestLogRetryState,
  RequestLogReceiptLineState,
  RequestLogPageSize,
  RequestLogOperation,
  RequestLogRouteMode,
  RequestLogDispatchState,
  RequestLogUpstreamProtocol,
  RequestLogFailureCategory,
  RequestLogFilters,
  RequestLogPricingLineDto,
  RequestLogPricingReceiptDto,
  RequestLogFeedbackDto,
  RequestLogAttemptDto,
  RequestLogReasoningDto,
  RequestLogItemDto,
  RequestLogDetailDto,
  RequestLogPageDto,
  RequestLogFacetsDto,
} from './request-logs/contracts'

// Request-log operations are the client route operations plus the diagnostic
// executions that only exist as real upstream requests (fingerprint
// challenges). They are not channel routes, so they are listed here instead of
// in the channel contract.
export const requestLogOperationValues = [
  'chat_completion',
  'responses_create',
  'responses_retrieve',
  'responses_delete',
  'responses_cancel',
  'responses_input_items',
  'responses_compact',
  'responses_input_tokens',
  'count_tokens',
  'responses_passthrough',
  'images_generate',
  'images_edit',
  'embeddings_create',
  'rerank',
  'list_models',
  'probe',
  'modeltrace',
] as const

export type { FailureCategory } from '@shared/control/types'

export function projectRequestLogItem(value: unknown): RequestLogItemDto {
  return projectRequestLogItemRecord(value)
}

export function projectRequestLogDetail(value: unknown): RequestLogDetailDto {
  return {
    ...projectRequestLogItemRecord(value, ['attempts']),
    attempts: projectArray(projectRecord(value).attempts, projectRequestLogAttempt),
  }
}

export function projectRequestLogPage(value: unknown): RequestLogPageDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['items', 'next_cursor'])
  return {
    items: projectArray(record.items, projectRequestLogItem),
    next_cursor: record.next_cursor === null ? null : projectNonBlankString(record.next_cursor),
  }
}

export { normalizeRequestLogFilters } from './request-log-filters'

export function projectRequestLogFacets(value: unknown): RequestLogFacetsDto {
  return projectRequestLogFacetsRecord(value)
}

export function requestLogFacetsQueryOptions(
  client: ApiClient,
  filters: RequestLogFilters,
  enabled: boolean,
) {
  const normalized = normalizeRequestLogFilters(filters)
  return {
    queryKey: [...controlQueryKeys.logs.all, 'facets', normalized],
    queryFn: async ({ signal }: QueryFunctionContext) => {
      const params = new URLSearchParams()
      for (const field of requestLogFilterFields) {
        const value = normalized[field]
        if (value !== undefined) params.append(field, String(value))
      }
      const query = params.toString()
      const path: `/api/${string}` = query ? `/api/logs/facets?${query}` : '/api/logs/facets'
      return projectRequestLogFacets(await client.request(path, { method: 'GET', signal }))
    },
    enabled,
  }
}

export function requestLogQueryIdentity(filters: RequestLogFilters) {
  return controlQueryKeys.logs.list(normalizeRequestLogFilters(filters))
}

export async function listRequestLogs(
  client: ApiClient,
  filters: RequestLogFilters,
  cursor?: string,
  signal?: AbortSignal,
): Promise<RequestLogPageDto> {
  const params = new URLSearchParams()
  for (const field of requestLogFilterFields) {
    const value = filters[field]
    if (value !== undefined) params.append(field, String(value))
  }
  if (cursor !== undefined) params.append('cursor', cursor)
  const query = params.toString()
  const path: `/api/${string}` = query === '' ? '/api/logs' : `/api/logs?${query}`
  return projectRequestLogPage(await client.request(path, { method: 'GET', signal }))
}

export async function getRequestLog(
  client: ApiClient,
  requestID: string,
  signal?: AbortSignal,
): Promise<RequestLogDetailDto> {
  if (!requestIDPattern.test(requestID)) throw new InvalidResponseError()
  return projectRequestLogDetail(
    await client.request(`/api/logs/${encodeURIComponent(requestID)}`, { method: 'GET', signal }),
  )
}

export function requestLogQueryOptions(
  client: ApiClient,
  filters: RequestLogFilters,
  cursor: string | undefined,
  enabled: boolean = true,
) {
  return {
    queryKey: [...requestLogQueryIdentity(filters), 'cursor', cursor ?? null],
    queryFn: ({ signal }: QueryFunctionContext) => listRequestLogs(client, filters, cursor, signal),
    placeholderData: keepPreviousData,
    enabled: enabled,
  }
}

export function requestLogDetailQueryOptions(client: ApiClient, requestID: string | undefined) {
  return {
    queryKey:
      requestID === undefined
        ? controlQueryKeys.logs.details()
        : controlQueryKeys.logs.detail(requestID),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const id = requestID
      if (id === undefined) throw new InvalidResponseError()
      return getRequestLog(client, id, signal)
    },
    enabled: requestID !== undefined,
    gcTime: 0,
  }
}
