import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { controlQueryKeys } from '@shared/control/query-keys'
import { accessKeyOptionsQueryOptions } from '@shared/control/resources/access-keys'
import { listChannels } from '@shared/control/resources/channels'
import { groupOptionsQueryOptions } from '@shared/control/resources/groups'
import {
  requestLogQueryOptions,
  requestLogFacetsQueryOptions,
  type RequestLogFilters,
} from '@shared/control/resources/request-logs'
import {
  createLogFilterDraft,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import { logsMonitorQuery, type LogsMonitorState } from '@shared/routing/logs-route'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'

import { useCollectionLoading } from '../../app/collection-loading'
import { useAppServices } from '../../app/services'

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
  const [appliedSync, setAppliedSync] = useState(filterSignature)
  if (appliedSync !== filterSignature) {
    setAppliedSync(filterSignature)
    if (preserveDraftFor !== filterSignature) {
      setDraft(createLogFilterDraft(appliedFilters))
      setFilterErrors(
        invalidAffinityKey !== undefined ? { affinity_key: 'monitor.logs.errors.affinityKey' } : {},
      )
    }
    setPreserveDraftFor(null)
    setPaginationPending(false)
    setPageTransitionOrigin(null)
  }

  const [detailSync, setDetailSync] = useState(selectedRequestID)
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
  useEffect(() => {
    if (pathname !== logsPath) return
    if (pendingRestore === null) return
    const origin = pendingRestore
    void navigateLogs(logsMonitorQuery(appliedFilters, origin), true).finally(() =>
      setPendingRestore((current) => (current === origin ? null : current)),
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mirrors the classic isError watch edge
  }, [pendingRestore])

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
  const logsRefreshing =
    loading.refreshing ||
    (!isAccessKey && groupsQuery.data !== undefined && groupsQuery.isFetching) ||
    (!isAccessKey && channelsQuery.data !== undefined && channelsQuery.isFetching) ||
    (!isAccessKey && accessKeyOptionsQuery.data !== undefined && accessKeyOptionsQuery.isFetching)
  const paginationBusy = paginationPending || logsQuery.isFetching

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
