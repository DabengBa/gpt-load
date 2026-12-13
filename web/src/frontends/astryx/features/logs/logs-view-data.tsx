import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { controlQueryKeys } from '@shared/control/query-keys'
import { accessKeyOptionsQueryOptions } from '@shared/control/resources/access-keys'
import { listChannels } from '@shared/control/resources/channels'
import { groupOptionsQueryOptions } from '@shared/control/resources/groups'
import {
  requestLogQueryOptions,
  requestLogFacetsQueryOptions,
  type RequestLogFilters,
} from '@shared/control/resources/request-logs'
import type { LogFilterDraft, LogFilterErrors } from '@shared/domain/monitor/log-filters'
import type { LogsMonitorState } from '@shared/routing/logs-route'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'

import { useCollectionLoading } from '../../app/collection-loading'
import { useAppServices } from '../../app/services'
import {
  deriveRefreshState,
  syncAppliedFilters,
  useRenderSyncFlags,
  useRestorePagination,
} from './logs-view-data-effects'

export interface LogsViewDataInput {
  apiClient: ReturnType<typeof useAppServices>['apiClient']
  isAccessKey: boolean
  invalidAffinityKey: string | undefined
  appliedFilters: RequestLogFilters
  filterSignature: string
  preserveDraftFor: string | null
  setDraft: (draft: LogFilterDraft | ((prev: LogFilterDraft) => LogFilterDraft)) => void
  setFilterErrors: (errors: LogFilterErrors | ((prev: LogFilterErrors) => LogFilterErrors)) => void
  setPreserveDraftFor: (value: string | null) => void
  selectedRequestID: string | undefined
  setDetailClosing: (value: boolean) => void
  currentCursor: string | undefined
  paginationPending: boolean
  pageTransitionOrigin: LogsMonitorState | null
  setPaginationPending: (value: boolean) => void
  setPageTransitionOrigin: (value: LogsMonitorState | null) => void
  pathname: string
  logsPath: string
  navigateLogs: (query: SharedRouteQueryRaw, replace?: boolean) => Promise<unknown>
}

export function useLogsViewData({
  apiClient,
  isAccessKey,
  invalidAffinityKey,
  appliedFilters,
  filterSignature,
  preserveDraftFor,
  setDraft,
  setFilterErrors,
  setPreserveDraftFor,
  selectedRequestID,
  setDetailClosing,
  currentCursor,
  paginationPending,
  pageTransitionOrigin,
  setPaginationPending,
  setPageTransitionOrigin,
  pathname,
  logsPath,
  navigateLogs,
}: LogsViewDataInput) {
  const { appliedSync, detailSync, setAppliedSync, setDetailSync } = useRenderSyncFlags({
    filterSignature,
    selectedRequestID,
  })
  if (appliedSync !== filterSignature) {
    setAppliedSync(filterSignature)
    syncAppliedFilters({
      filterSignature,
      preserveDraftFor,
      appliedFilters,
      invalidAffinityKey,
      setDraft,
      setFilterErrors,
      setPreserveDraftFor,
      setPaginationPending,
      setPageTransitionOrigin,
    })
  }

  if (detailSync !== selectedRequestID) {
    setDetailSync(selectedRequestID)
    setDetailClosing(false)
  }

  const groupsQuery = useQuery(groupOptionsQueryOptions(apiClient, !isAccessKey))
  const facetsQuery = useQuery(
    requestLogFacetsQueryOptions(
      apiClient,
      appliedFilters,
      !isAccessKey && invalidAffinityKey === undefined,
    ),
  )
  const channelsQuery = useQuery({
    queryKey: controlQueryKeys.channels.list(''),
    queryFn: ({ signal }) => listChannels(apiClient, '', signal),
    enabled: !isAccessKey,
    staleTime: 5 * 60 * 1_000,
  })
  const accessKeyOptionsQuery = useQuery(accessKeyOptionsQueryOptions(apiClient, !isAccessKey))
  const logsQuery = useQuery({
    ...requestLogQueryOptions(apiClient, appliedFilters, currentCursor),
    enabled: invalidAffinityKey === undefined,
  })
  const logs = logsQuery.data?.items ?? []

  const [dataSync, setDataSync] = useState(0)
  if (logsQuery.dataUpdatedAt > 0 && logsQuery.dataUpdatedAt !== dataSync) {
    setDataSync(logsQuery.dataUpdatedAt)
    setPaginationPending(false)
    setPageTransitionOrigin(null)
  }

  const [pendingRestore, setPendingRestore] = useState<LogsMonitorState | null>(null)
  if (logsQuery.isError && pageTransitionOrigin !== null && pendingRestore === null) {
    setPendingRestore(pageTransitionOrigin)
    setPaginationPending(false)
    setPageTransitionOrigin(null)
  }
  useRestorePagination({
    pathname,
    logsPath,
    pendingRestore,
    appliedFilters,
    navigateLogs,
    setPendingRestore,
  })

  const loading = useCollectionLoading(
    {
      pending: logsQuery.isPending,
      placeholder: logsQuery.isPlaceholderData,
      fetching: logsQuery.isFetching,
      hasData: logsQuery.data !== undefined,
      itemCount: logs.length,
    },
    { fallbackRows: 20 },
  )
  const { logsRefreshing, paginationBusy } = deriveRefreshState({
    isAccessKey,
    refreshing: loading.refreshing,
    groupsFetching: groupsQuery.data !== undefined && groupsQuery.isFetching,
    channelsFetching: channelsQuery.data !== undefined && channelsQuery.isFetching,
    accessKeysFetching:
      accessKeyOptionsQuery.data !== undefined && accessKeyOptionsQuery.isFetching,
    paginationPending,
    logsFetching: logsQuery.isFetching,
  })

  return {
    appliedSync,
    setAppliedSync,
    detailSync,
    setDetailSync,
    dataSync,
    setDataSync,
    pendingRestore,
    setPendingRestore,
    groupsQuery,
    facetsQuery,
    channelsQuery,
    accessKeyOptionsQuery,
    logsQuery,
    logs,
    loading,
    logsRefreshing,
    paginationBusy,
  }
}
