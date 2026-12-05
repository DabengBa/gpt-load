import { useRef, useState } from 'react'

import {
  createLogFilterDraft,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import type { LogsMonitorState } from '@shared/routing/logs-route'

export interface LogsViewStateInput {
  invalidAffinityKey: string | undefined
  appliedFilters: RequestLogFilters
  routeState: LogsMonitorState
}

export function useLogsViewState({
  invalidAffinityKey,
  appliedFilters,
  routeState,
}: LogsViewStateInput) {
  const detailClosingState = useState(false)
  const paginationPendingState = useState(false)
  const pageTransitionOriginState = useState<LogsMonitorState | null>(null)
  const [draft, setDraft] = useState<LogFilterDraft>(() =>
    createLogFilterDraft(appliedFilters),
  )
  const preserveDraftForState = useState<string | null>(null)
  const [filterErrors, setFilterErrors] = useState<LogFilterErrors>(() =>
    invalidAffinityKey !== undefined ? { affinity_key: 'monitor.logs.errors.affinityKey' } : {},
  )
  const detailFocusTimerRef = useRef<number | undefined>(undefined)
  const pendingDetailNavRef = useRef<Promise<unknown> | undefined>(undefined)
  const selectedRequestID = routeState.selectedRequestID
  const advancedOpen = routeState.filtersOpen
  const currentCursor = routeState.cursorHistory.at(-1)
  const currentPage = routeState.cursorHistory.length + 1

  return {
    detailClosing: detailClosingState[0],
    setDetailClosing: detailClosingState[1],
    paginationPending: paginationPendingState[0],
    setPaginationPending: paginationPendingState[1],
    pageTransitionOrigin: pageTransitionOriginState[0],
    setPageTransitionOrigin: pageTransitionOriginState[1],
    preserveDraftFor: preserveDraftForState[0],
    setPreserveDraftFor: preserveDraftForState[1],
    invalidAffinityKey,
    detailClosingState,
    paginationPendingState,
    pageTransitionOriginState,
    draft,
    setDraft,
    preserveDraftForState,
    filterErrors,
    setFilterErrors,
    detailFocusTimerRef,
    pendingDetailNavRef,
    selectedRequestID,
    advancedOpen,
    currentCursor,
    currentPage,
  }
}
