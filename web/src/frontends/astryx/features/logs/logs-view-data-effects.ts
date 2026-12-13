import { useEffect, useState } from 'react'

import {
  createLogFilterDraft,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import { logsMonitorQuery, type LogsMonitorState } from '@shared/routing/logs-route'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'

export interface RefreshDerivationInput {
  isAccessKey: boolean
  refreshing: boolean
  groupsFetching: boolean
  channelsFetching: boolean
  accessKeysFetching: boolean
  paginationPending: boolean
  logsFetching: boolean
}

export function deriveRefreshState(input: RefreshDerivationInput): {
  logsRefreshing: boolean
  paginationBusy: boolean
} {
  return {
    logsRefreshing:
      input.refreshing ||
      (!input.isAccessKey && input.groupsFetching) ||
      (!input.isAccessKey && input.channelsFetching) ||
      (!input.isAccessKey && input.accessKeysFetching),
    paginationBusy: input.paginationPending || input.logsFetching,
  }
}

export interface AppliedFilterSyncInput {
  filterSignature: string
  preserveDraftFor: string | null
  appliedFilters: RequestLogFilters
  invalidAffinityKey: string | undefined
  setDraft: (draft: LogFilterDraft | ((prev: LogFilterDraft) => LogFilterDraft)) => void
  setFilterErrors: (errors: LogFilterErrors | ((prev: LogFilterErrors) => LogFilterErrors)) => void
  setPreserveDraftFor: (value: string | null) => void
  setPaginationPending: (value: boolean) => void
  setPageTransitionOrigin: (value: LogsMonitorState | null) => void
}

export function syncAppliedFilters(input: AppliedFilterSyncInput): void {
  const {
    filterSignature,
    preserveDraftFor,
    appliedFilters,
    invalidAffinityKey,
    setDraft,
    setFilterErrors,
    setPreserveDraftFor,
    setPaginationPending,
    setPageTransitionOrigin,
  } = input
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

export interface RestorePaginationInput {
  pathname: string
  logsPath: string
  pendingRestore: LogsMonitorState | null
  appliedFilters: RequestLogFilters
  navigateLogs: (query: SharedRouteQueryRaw, replace?: boolean) => Promise<unknown>
  setPendingRestore: (
    value: LogsMonitorState | ((current: LogsMonitorState | null) => LogsMonitorState | null),
  ) => void
}

export function useRenderSyncFlags({
  filterSignature,
  selectedRequestID,
}: {
  filterSignature: string
  selectedRequestID: string | undefined
}): {
  appliedSync: string
  detailSync: string | undefined
  setAppliedSync: (value: string) => void
  setDetailSync: (value: string | undefined) => void
} {
  const [appliedSync, setAppliedSync] = useState(filterSignature)
  const [detailSync, setDetailSync] = useState(selectedRequestID)
  return { appliedSync, detailSync, setAppliedSync, setDetailSync }
}

export function useRestorePagination(input: RestorePaginationInput): void {
  const { pathname, logsPath, pendingRestore, appliedFilters, navigateLogs, setPendingRestore } =
    input
  useEffect(() => {
    if (pathname !== logsPath) return
    if (pendingRestore === null) return
    const origin = pendingRestore
    void navigateLogs(logsMonitorQuery(appliedFilters, origin), true).finally(() =>
      setPendingRestore((current) => (current === origin ? null : current)),
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mirrors the classic isError watch edge
  }, [pendingRestore])
}
