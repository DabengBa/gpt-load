import { useRouter } from '@tanstack/react-router'
import type { RefObject } from 'react'

import {
  createLogFilterDraft,
  parseAppliedLogFilterState,
  serializeAppliedLogFilters,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import {
  logsMonitorQuery,
  parseLogsMonitorState,
  scopeAccessKeyLogFilters,
} from '@shared/routing/logs-route'

export interface CommitLogFiltersInput {
  filters: RequestLogFilters
  router: ReturnType<typeof useRouter>
  isAccessKey: boolean
  pendingDetailNavRef: RefObject<Promise<unknown> | undefined>
  setPreserveDraftFor: (value: string | null) => void
  setDraft: (value: ReturnType<typeof createLogFilterDraft>) => void
  setFilterErrors: (value: LogFilterErrors) => void
  refreshLogs: () => Promise<void>
  navigateLogs: (query: ReturnType<typeof logsMonitorQuery>, replace?: boolean) => Promise<unknown>
}

export async function commitLogFilters({
  filters,
  router,
  isAccessKey,
  pendingDetailNavRef,
  setPreserveDraftFor,
  setDraft,
  setFilterErrors,
  refreshLogs,
  navigateLogs,
}: CommitLogFiltersInput): Promise<void> {
  if (pendingDetailNavRef.current) await pendingDetailNavRef.current
  const liveSearch = router.state.location.search as Record<string, unknown>
  const liveState = parseLogsMonitorState(liveSearch)
  const liveParsed = parseAppliedLogFilterState(liveSearch)
  const liveInvalid = isAccessKey ? undefined : liveParsed.invalidAffinityKey
  const liveFilters = isAccessKey
    ? scopeAccessKeyLogFilters(liveParsed.filters)
    : liveParsed.filters
  const liveSignature = JSON.stringify([serializeAppliedLogFilters(liveFilters), liveInvalid])

  const scoped = isAccessKey ? scopeAccessKeyLogFilters(filters) : filters
  const serialized = serializeAppliedLogFilters(scoped)
  const nextSignature = JSON.stringify([serialized, undefined])
  setPreserveDraftFor(null)
  setDraft(createLogFilterDraft(scoped))
  setFilterErrors({})

  if (
    nextSignature === liveSignature &&
    liveState.cursorHistory.length === 0 &&
    liveState.selectedRequestID === undefined &&
    !liveState.filtersOpen
  ) {
    await refreshLogs()
    return
  }

  await navigateLogs(logsMonitorQuery(scoped))
}
