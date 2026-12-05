import type { ApiClient } from '@shared/http/client'
import type {
  GroupCollectionFilters,
  GroupCollectionResponseDto,
  GroupModelsDto,
  GroupOptionDto,
  GroupSettingsDto,
  GroupSummaryDto,
} from '@shared/control/types'
import type { QueryFunctionContext } from '@tanstack/query-core'
import { controlQueryKeys, normalizeGroupCollectionFilters } from '@shared/control/query-keys'
import { projectGroupCollection, projectGroupOptions } from './collection-projection'
import { InvalidResponseError } from '@shared/http/errors'
import { projectGroupModels, projectGroupSettings, projectGroupSummary } from './group-projection'
import { keepPreviousData } from '@tanstack/query-core'
import { siteInfoPendingRefetchIntervalMs, siteInfoVisibleRefetchIntervalMs } from './contracts'

export async function listGroupCollection(
  client: ApiClient,
  filters: GroupCollectionFilters,
  signal?: AbortSignal,
): Promise<GroupCollectionResponseDto> {
  const normalized = normalizeGroupCollectionFilters(filters)
  const params = new URLSearchParams()
  params.set('include', 'site_info')
  params.set('sort', normalized.sort)
  params.set('page', String(normalized.page))
  params.set('page_size', String(normalized.page_size))
  if (normalized.q !== undefined) params.set('q', normalized.q)
  if (normalized.status !== undefined) params.set('status', normalized.status)
  const result = projectGroupCollection(
    await client.request(`/api/groups?${params.toString()}`, { method: 'GET', signal }),
  )
  if (result.pagination.page !== normalized.page) throw new InvalidResponseError()
  return result
}

export async function listGroupOptions(
  client: ApiClient,
  signal?: AbortSignal,
): Promise<GroupOptionDto[]> {
  return projectGroupOptions(await client.request('/api/groups/options', { method: 'GET', signal }))
}

export async function getGroupSummary(
  client: ApiClient,
  groupID: number,
  signal?: AbortSignal,
): Promise<GroupSummaryDto> {
  return projectGroupSummary(
    await client.request(`/api/groups/${groupID}`, { method: 'GET', signal }),
  )
}

export async function getGroupSettings(
  client: ApiClient,
  groupID: number,
  signal?: AbortSignal,
): Promise<GroupSettingsDto> {
  return projectGroupSettings(
    await client.request(`/api/groups/${groupID}/settings?include=site_info`, {
      method: 'GET',
      signal,
    }),
  )
}

export async function getGroupModels(
  client: ApiClient,
  groupID: number,
  signal?: AbortSignal,
): Promise<GroupModelsDto> {
  return projectGroupModels(
    await client.request(`/api/groups/${groupID}/models?include_schedule=true`, {
      method: 'GET',
      signal,
    }),
  )
}

export const manualGroupQueryOptions = {
  staleTime: Number.POSITIVE_INFINITY,
  refetchOnWindowFocus: false,
  refetchOnReconnect: false,
} as const

/** Read-only group projections may lag briefly, but must not become a manual snapshot. */
export const readOnlyGroupQueryOptions = {
  staleTime: 30_000,
  refetchOnWindowFocus: true,
  refetchOnReconnect: true,
} as const

export function groupCollectionQueryOptions(client: ApiClient, filters: GroupCollectionFilters) {
  const key = controlQueryKeys.groups.collection(filters)
  return {
    ...readOnlyGroupQueryOptions,
    queryKey: key,
    queryFn: ({ queryKey, signal }: QueryFunctionContext<typeof key>) =>
      listGroupCollection(client, queryKey[3], signal),
    placeholderData: keepPreviousData,
    // A pending site info resolves on the next sync tick; a resolved snapshot changes at
    // the next 60 minute backend sync, which a visible page picks up within a minute.
    // Polling pauses while the tab is hidden and resumes through the visibility refetch.
    refetchIntervalInBackground: false,
    refetchInterval: (query: { state: { data: GroupCollectionResponseDto | undefined } }) =>
      query.state.data?.items.some((item) => item.site_info?.status === 'pending')
        ? siteInfoPendingRefetchIntervalMs
        : siteInfoVisibleRefetchIntervalMs,
  }
}

export function groupOptionsQueryOptions(client: ApiClient, enabled: boolean = true) {
  return {
    ...readOnlyGroupQueryOptions,
    queryKey: controlQueryKeys.groups.options(),
    queryFn: ({ signal }: QueryFunctionContext) => listGroupOptions(client, signal),
    enabled: enabled,
    // Group 选项目录可能由其他页面或标签页修改，进入消费者页面时必须重新校验。
    refetchOnMount: 'always' as const,
  }
}

export function groupSummaryQueryOptions(client: ApiClient, groupID: number | undefined) {
  return {
    ...readOnlyGroupQueryOptions,
    queryKey:
      groupID === undefined
        ? controlQueryKeys.groups.summaries()
        : controlQueryKeys.groups.summary(groupID),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const id = groupID
      if (id === undefined) throw new InvalidResponseError()
      return getGroupSummary(client, id, signal)
    },
    enabled: groupID !== undefined,
  }
}

export function groupSettingsQueryOptions(client: ApiClient, groupID: number | undefined) {
  return {
    ...manualGroupQueryOptions,
    queryKey:
      groupID === undefined
        ? controlQueryKeys.groups.settingsAll()
        : controlQueryKeys.groups.settings(groupID),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const id = groupID
      if (id === undefined) throw new InvalidResponseError()
      return getGroupSettings(client, id, signal)
    },
    enabled: groupID !== undefined,
    // Same cadence as the collection: follow a pending fetch closely, then poll once a
    // minute so a snapshot written by the 60 minute backend sync appears without a
    // reload. Unsaved drafts are protected by the hydration guards in the settings tab.
    refetchIntervalInBackground: false,
    refetchInterval: (query: { state: { data: GroupSettingsDto | undefined } }) =>
      query.state.data?.site_access?.snapshot?.status === 'pending'
        ? siteInfoPendingRefetchIntervalMs
        : siteInfoVisibleRefetchIntervalMs,
  }
}

export function groupModelsQueryOptions(client: ApiClient, groupID: number | undefined) {
  return {
    ...manualGroupQueryOptions,
    queryKey:
      groupID === undefined
        ? controlQueryKeys.groups.modelsAll()
        : controlQueryKeys.groups.models(groupID),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const id = groupID
      if (id === undefined) throw new InvalidResponseError()
      return getGroupModels(client, id, signal)
    },
    enabled: groupID !== undefined,
  }
}
