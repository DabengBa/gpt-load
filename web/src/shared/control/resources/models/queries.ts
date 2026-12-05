import type { ModelCollectionDto, ModelCollectionFilters, UpstreamModelDetailDto } from './types'
import type { ApiClient } from '@shared/http/client'
import type { QueryFunctionContext } from '@tanstack/query-core'
import { invalidResponse, projectModelCollection, projectUpstreamModelDetail } from './projection'
import { controlQueryKeys } from '@shared/control/query-keys'
import { keepPreviousData } from '@tanstack/query-core'

export function normalizeModelCollectionFilters(
  filters: ModelCollectionFilters,
): ModelCollectionFilters {
  const normalized: ModelCollectionFilters = {
    group_status: filters.group_status,
    pricing_status: filters.pricing_status,
    page: filters.page,
    page_size: filters.page_size,
  }
  const query = filters.q?.trim()
  if (query) normalized.q = [...query].slice(0, 200).join('')
  return normalized
}

export async function listModels(
  client: ApiClient,
  filters: ModelCollectionFilters,
  signal?: AbortSignal,
  isAccessKey = false,
): Promise<ModelCollectionDto> {
  const normalized = normalizeModelCollectionFilters(filters)
  const params = new URLSearchParams({
    group_status: normalized.group_status,
    pricing_status: normalized.pricing_status,
    page: String(normalized.page),
    page_size: String(normalized.page_size),
  })
  if (normalized.q !== undefined) params.set('q', normalized.q)
  const result = projectModelCollection(
    await client.request(`/api/models?${params.toString()}`, { method: 'GET', signal }),
    isAccessKey,
  )
  if (
    result.pagination.page !== normalized.page ||
    result.pagination.page_size !== normalized.page_size
  ) {
    invalidResponse()
  }
  return result
}

export async function getUpstreamModelDetail(
  client: ApiClient,
  priceID: number,
  signal?: AbortSignal,
): Promise<UpstreamModelDetailDto> {
  return projectUpstreamModelDetail(
    await client.request(`/api/model-prices/${priceID}`, { method: 'GET', signal }),
  )
}

export function modelCollectionQueryOptions(
  client: ApiClient,
  filters: ModelCollectionFilters,
  isAccessKey: boolean = false,
) {
  const key = controlQueryKeys.models.collection(normalizeModelCollectionFilters(filters))
  return {
    queryKey: key,
    queryFn: ({ queryKey, signal }: QueryFunctionContext<typeof key>) =>
      listModels(client, queryKey[3], signal, isAccessKey),
    placeholderData: keepPreviousData,
  }
}
