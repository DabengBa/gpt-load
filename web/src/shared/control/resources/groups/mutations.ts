import type { ApiClient } from '@shared/http/client'
import type {
  CredentialImportRequest,
  CredentialImportResult,
  GroupCopyResult,
  GroupCreateRequest,
  GroupCreateResult,
  GroupModelUpdateDto,
  GroupModelsReplaceRequest,
  GroupSettingsUpdateRequest,
  ModelDiscoveryRequest,
  ModelDiscoveryResult,
} from './contracts'
import type {
  GroupModelsDto,
  GroupOptionDto,
  GroupSettingsDto,
  GroupSummaryDto,
} from '@shared/control/types'
import type { QueryClient } from '@tanstack/query-core'
import { projectGroupModels, projectGroupSettings } from './group-projection'
import {
  projectCredentialImportResult,
  projectDiscoveryResult,
  projectGroupCopyResult,
  projectGroupCreateResult,
} from './collection-projection'
import { controlQueryKeys } from '@shared/control/query-keys'

export async function updateGroupSettings(
  client: ApiClient,
  groupID: number,
  body: GroupSettingsUpdateRequest,
  signal?: AbortSignal,
): Promise<GroupSettingsDto> {
  return projectGroupSettings(
    await client.request(`/api/groups/${groupID}/settings?include=site_info`, {
      method: 'PUT',
      json: body,
      signal,
    }),
  )
}

export async function updateGroupConfiguration(
  client: ApiClient,
  groupID: number,
  settings: GroupSettingsUpdateRequest,
  models: GroupModelUpdateDto[],
  signal?: AbortSignal,
): Promise<GroupSettingsDto> {
  return projectGroupSettings(
    await client.request(`/api/groups/${groupID}/configuration`, {
      method: 'PUT',
      json: { settings, models },
      signal,
    }),
  )
}

export async function deleteGroup(
  client: ApiClient,
  groupID: number,
  signal?: AbortSignal,
): Promise<void> {
  await client.request(`/api/groups/${groupID}`, { method: 'DELETE', signal })
}

export async function retryGroupSiteInfo(client: ApiClient, groupID: number): Promise<void> {
  await client.request(`/api/groups/${groupID}/site-info/retry`, { method: 'POST' })
}

export async function discoverModels(
  client: ApiClient,
  body: ModelDiscoveryRequest,
  signal?: AbortSignal,
): Promise<ModelDiscoveryResult> {
  return projectDiscoveryResult(
    await client.request('/api/models/discover', {
      method: 'POST',
      json: body,
      signal,
    }),
  )
}

export async function discoverGroupModels(
  client: ApiClient,
  groupID: number,
  signal?: AbortSignal,
): Promise<ModelDiscoveryResult> {
  return projectDiscoveryResult(
    await client.request(`/api/groups/${groupID}/models/discover`, {
      method: 'POST',
      signal,
    }),
  )
}

export async function replaceGroupModelsResource(
  client: ApiClient,
  groupID: number,
  body: GroupModelsReplaceRequest,
  signal?: AbortSignal,
): Promise<GroupModelsDto> {
  return projectGroupModels(
    await client.request(`/api/groups/${groupID}/models?include_schedule=true`, {
      method: 'PUT',
      json: body,
      signal,
    }),
  )
}

/** Cache writes are exact and never cause a background refetch. */
export function cacheGroupSettings(
  queryClient: QueryClient,
  groupID: number,
  settings: GroupSettingsDto,
): void {
  queryClient.setQueryData(controlQueryKeys.groups.settings(groupID), settings)
}

/** Prevent a pre-recovery poll from replacing a newer authoritative read. */
export async function cacheRecoveredGroupSettings(
  queryClient: QueryClient,
  groupID: number,
  settings: GroupSettingsDto,
): Promise<void> {
  await queryClient.cancelQueries({
    queryKey: controlQueryKeys.groups.settings(groupID),
    exact: true,
  })
  cacheGroupSettings(queryClient, groupID, settings)
}

/** Invalidate cached resources whose representations derive from Group models. */
export async function invalidateGroupModelDependents(
  queryClient: QueryClient,
  groupID: number,
): Promise<void> {
  await invalidateGroupDependents(queryClient, [
    {
      queryKey: controlQueryKeys.groups.summary(groupID),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.collectionAll,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.options(),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.home.base(),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.modelPrices(),
      refetchType: 'none',
    },
    {
      queryKey: controlQueryKeys.models.all,
      refetchType: 'none',
    },
    {
      queryKey: controlQueryKeys.modelRouteSchedule.all,
      refetchType: 'active',
    },
  ])
}

/** Settings can change every Group representation; refresh active consumers and stale the rest. */
export async function invalidateGroupSettingsDependents(
  queryClient: QueryClient,
  groupID: number,
): Promise<void> {
  await invalidateGroupDependents(queryClient, [
    // Credentials and provider URL drive site announcements, so an active announcements
    // view must reload together with the settings that changed them.
    {
      queryKey: ['control', 'announcements'],
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.summary(groupID),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.models(groupID),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.credentialsAll(groupID),
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.collectionAll,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.groups.options(),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.home.base(),
      exact: true,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.modelPrices(),
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.models.all,
      refetchType: 'active',
    },
    {
      queryKey: controlQueryKeys.modelRouteSchedule.all,
      refetchType: 'active',
    },
  ])
}

export async function invalidateGroupDependents(
  queryClient: QueryClient,
  queries: readonly Parameters<QueryClient['invalidateQueries']>[0][],
): Promise<void> {
  await Promise.all(queries.map((filters) => queryClient.invalidateQueries(filters)))
}

export async function cacheGroupModels(
  queryClient: QueryClient,
  groupID: number,
  models: GroupModelsDto,
): Promise<void> {
  await queryClient.cancelQueries({
    queryKey: controlQueryKeys.groups.models(groupID),
    exact: true,
  })
  queryClient.setQueryData(controlQueryKeys.groups.models(groupID), models)
  queryClient.setQueryData<GroupSummaryDto>(controlQueryKeys.groups.summary(groupID), (summary) =>
    summary === undefined ? summary : { ...summary, model_count: models.total },
  )
  const clientModels = models.items.map(({ client_model: clientModel }) => clientModel)
  queryClient.setQueryData<GroupOptionDto[]>(controlQueryKeys.groups.options(), (options) =>
    options?.map((option) =>
      option.id === groupID ? { ...option, models: clientModels } : option,
    ),
  )
}

/** Remove every cache entry whose identity is the deleted Group, including filtered key pages. */
export function clearGroupResourceCaches(queryClient: QueryClient, groupID: number): void {
  queryClient.removeQueries({ queryKey: controlQueryKeys.groups.summary(groupID), exact: true })
  queryClient.removeQueries({ queryKey: controlQueryKeys.groups.models(groupID), exact: true })
  queryClient.removeQueries({ queryKey: controlQueryKeys.groups.settings(groupID), exact: true })
  queryClient.removeQueries({
    queryKey: controlQueryKeys.groups.credentialsAll(groupID),
    exact: false,
  })
}

export async function createGroup(
  client: ApiClient,
  body: GroupCreateRequest,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<GroupCreateResult> {
  return projectGroupCreateResult(
    await client.request('/api/groups', {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      json: body,
      signal,
    }),
  )
}

export async function copyGroup(
  client: ApiClient,
  groupID: number,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<GroupCopyResult> {
  return projectGroupCopyResult(
    await client.request(`/api/groups/${groupID}/copy`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      json: {},
      signal,
    }),
  )
}

export async function importGroupCredentials(
  client: ApiClient,
  groupID: number,
  body: CredentialImportRequest,
  idempotencyKey: string,
  signal?: AbortSignal,
): Promise<CredentialImportResult> {
  return projectCredentialImportResult(
    await client.request(`/api/groups/${groupID}/credential`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      json: body,
      signal,
    }),
  )
}
