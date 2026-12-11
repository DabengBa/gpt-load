import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useRouterState } from '@tanstack/react-router'
import { useRef, useState } from 'react'

import { channelsQueryOptions } from '@shared/control/resources/channels'
import {
  groupModelsQueryOptions,
  type ModelDiscoveryBaseURLSuggestion,
} from '@shared/control/resources/groups'
import type { ModelDraftItem, ModelNameConflict } from '@shared/domain/groups/models/model-diff'
import { parseGroupModelsRouteQuery } from '@shared/routing/group-detail-route'
import type { SharedRouteQuery } from '@shared/routing/route-query'

import { useStableLoading } from '../../../app/collection-loading'
import { useAppServices } from '../../../app/services'

import { pickGroupModelProbeData } from './group-models-tab-data-fields'
import { useGroupModelProbe } from './use-group-model-probe'

export function useGroupModelsTabData({
  groupId,
  channelId,
  enabled,
}: {
  groupId: number
  channelId: string
  enabled: boolean
}) {
  const { apiClient } = useAppServices()
  const queryClient = useQueryClient()

  const rawSearch = useRouterState({
    select: (state) => state.location.search as SharedRouteQuery,
  })
  const routeState = parseGroupModelsRouteQuery(rawSearch)
  const query = useQuery(groupModelsQueryOptions(apiClient, groupId))
  const channelsQuery = useQuery(channelsQueryOptions(apiClient, ''))
  const supportsModelDiscovery =
    channelsQuery.data?.items.find(({ channel_id }) => channel_id === channelId)?.capabilities
      .model_discovery === true
  const initialLoading = useStableLoading(query.isPending && query.data === undefined)
  const queryRefreshing = query.data !== undefined && query.isFetching

  const [saved, setSaved] = useState<ModelDraftItem[]>([])
  const [draft, setDraft] = useState<ModelDraftItem[]>([])
  const [pending, setPending] = useState<'discover' | 'save' | 'sync' | null>(null)
  const [discoveryError, setDiscoveryError] = useState('')
  const [discoveryBaseURLSuggestion, setDiscoveryBaseURLSuggestion] =
    useState<ModelDiscoveryBaseURLSuggestion>()
  const [discoveryReady, setDiscoveryReady] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [recovery, setRecovery] = useState<'checking' | 'ready' | 'failed' | 'conflict' | null>(
    null,
  )
  const recoveryOperationRef = useRef<'sync' | 'save'>('save')
  const [serverConflicts, setServerConflicts] = useState<ModelNameConflict[]>([])
  const savedModelIDByKey = new Map<number, string>()
  for (const item of saved) savedModelIDByKey.set(item.key, item.id.trim())

  const { dialogs: probeDialogs, ...probeFields } = useGroupModelProbe({
    groupId,
    channelId,
    enabled,
    channels: channelsQuery.data,
    savedModelIDByKey,
  })

  return {
    groupId,
    apiClient,
    queryClient,
    query,
    channelsQuery,
    supportsModelDiscovery,
    initialLoading,
    queryRefreshing,
    routeState,
    saved,
    setSaved,
    draft,
    setDraft,
    pending,
    setPending,
    discoveryError,
    setDiscoveryError,
    discoveryBaseURLSuggestion,
    setDiscoveryBaseURLSuggestion,
    discoveryReady,
    setDiscoveryReady,
    saveError,
    setSaveError,
    recovery,
    setRecovery,
    recoveryOperationRef,
    serverConflicts,
    setServerConflicts,
    savedModelIDByKey,
    probeDialogs,
    ...pickGroupModelProbeData(probeFields),
  }
}
