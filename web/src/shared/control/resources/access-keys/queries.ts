import type { ApiClient } from '@shared/http/client'
import type {
  AccessKeyCollectionFilters,
  AccessKeyCollectionResponseDto,
  AccessKeyCreateResultDto,
  AccessKeyDto,
  AccessKeyOptionDto,
  AccessKeyRevealDto,
  AccessKeyRotateResultDto,
} from '@shared/control/types'
import type { QueryFunctionContext } from '@tanstack/query-core'
import type { CreateAccessKeyRequest, UpdateAccessKeyRequest } from './types'
import { controlQueryKeys, normalizeAccessKeyCollectionFilters } from '@shared/control/query-keys'
import {
  collectionItemFields,
  invalidResponse,
  metadataFields,
  optionFields,
  projectAccessKeyCollection,
  projectAccessKeyMetadata,
  projectAccessKeyOption,
} from './projection'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import { keepPreviousData } from '@tanstack/query-core'

export async function listAccessKeyCollection(
  client: ApiClient,
  filters: AccessKeyCollectionFilters,
  signal?: AbortSignal,
): Promise<AccessKeyCollectionResponseDto> {
  const normalized = normalizeAccessKeyCollectionFilters(filters)
  const params = new URLSearchParams({
    page: String(normalized.page),
    page_size: String(normalized.page_size),
  })
  if (normalized.q !== undefined) params.set('q', normalized.q)
  if (normalized.status !== undefined) params.set('status', normalized.status)
  const result = projectAccessKeyCollection(
    await client.request(`/api/access-keys?${params.toString()}`, { method: 'GET', signal }),
  )
  if (result.pagination.page !== normalized.page) invalidResponse()
  return result
}

export async function listAccessKeyOptions(
  client: ApiClient,
  signal?: AbortSignal,
): Promise<AccessKeyOptionDto[]> {
  return projectArray(
    await client.request('/api/access-keys/options', { method: 'GET', signal }),
    projectAccessKeyOption,
  )
}

export function accessKeyCollectionQueryOptions(
  client: ApiClient,
  filters: AccessKeyCollectionFilters,
) {
  const key = controlQueryKeys.accessKeys.collection(filters)
  return {
    queryKey: key,
    queryFn: ({ queryKey, signal }: QueryFunctionContext<typeof key>) =>
      listAccessKeyCollection(client, queryKey[3], signal),
    placeholderData: keepPreviousData,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  }
}

export function accessKeyOptionsQueryOptions(client: ApiClient, enabled: boolean = true) {
  return {
    queryKey: controlQueryKeys.accessKeys.options(),
    queryFn: ({ signal }: QueryFunctionContext) => listAccessKeyOptions(client, signal),
    enabled: enabled,
    gcTime: 0,
  }
}

export async function createAccessKey(
  client: ApiClient,
  body: CreateAccessKeyRequest,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<AccessKeyCreateResultDto> {
  const record = projectRecord(
    await client.request('/api/access-keys', {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      json: body,
      signal,
    }),
  )
  assertNoSecretLikeFields(record, [...metadataFields, 'key', 'replayed'])
  const key = record.key === undefined ? undefined : projectString(record.key)
  if (typeof record.replayed !== 'boolean') invalidResponse()
  const metadata = Object.fromEntries(metadataFields.map((field) => [field, record[field]]))
  return {
    ...projectAccessKeyMetadata(metadata),
    ...(key === undefined ? {} : { key }),
    replayed: record.replayed,
  }
}

export async function revealAccessKey(
  client: ApiClient,
  id: number,
  signal?: AbortSignal,
): Promise<AccessKeyRevealDto> {
  const record = projectRecord(
    await client.request(`/api/access-keys/${id}/reveal`, {
      method: 'POST',
      signal,
    }),
  )
  assertNoSecretLikeFields(record, ['id', 'key', 'revealed_at_ms'])
  if (projectSafeInteger(record.id, { minimum: 1 }) !== id) invalidResponse()
  return {
    id,
    key: projectString(record.key),
    revealed_at_ms: projectEpochMilliseconds(record.revealed_at_ms),
  }
}

export async function rotateAccessKey(
  client: ApiClient,
  id: number,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<AccessKeyRotateResultDto> {
  const record = projectRecord(
    await client.request(`/api/access-keys/${id}/rotate`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      signal,
    }),
  )
  assertNoSecretLikeFields(record, [...metadataFields, 'key', 'replayed'])
  const key = record.key === undefined ? undefined : projectString(record.key)
  if (typeof record.replayed !== 'boolean' || record.replayed === (key !== undefined)) {
    invalidResponse()
  }
  const metadata = Object.fromEntries(metadataFields.map((field) => [field, record[field]]))
  return {
    ...projectAccessKeyMetadata(metadata),
    ...(key === undefined ? {} : { key }),
    replayed: record.replayed,
  }
}

export async function updateAccessKey(
  client: ApiClient,
  id: number,
  body: UpdateAccessKeyRequest,
  signal?: AbortSignal,
): Promise<AccessKeyDto> {
  return projectAccessKeyMetadata(
    await client.request(`/api/access-keys/${id}`, {
      method: 'PUT',
      json: body,
      signal,
    }),
  )
}

export function deleteAccessKey(
  client: ApiClient,
  id: number,
  signal?: AbortSignal,
): Promise<void> {
  return client.request(`/api/access-keys/${id}`, { method: 'DELETE', signal })
}

export function resetAccessKeyCostLimits(
  client: ApiClient,
  id: number,
  ruleIDs: readonly number[],
  signal?: AbortSignal,
): Promise<void> {
  return client.request(`/api/access-keys/${id}/cost-limits/reset`, {
    method: 'POST',
    json: { rule_ids: ruleIDs },
    signal,
  })
}

export const accessKeyResources = {
  collection: {
    queryKey: controlQueryKeys.accessKeys.collectionAll,
    gcTime: 0,
    cleanup: 'authenticated-session',
    optimisticUpdates: false,
    allowedFields: collectionItemFields,
  },
  options: {
    queryKey: controlQueryKeys.accessKeys.options(),
    gcTime: 0,
    cleanup: 'authenticated-session',
    optimisticUpdates: false,
    allowedFields: optionFields,
  },
} as const
