import { useRouterState } from '@tanstack/react-router'
import { useMemo } from 'react'

import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import { parseAppliedLogFilterState } from '@shared/domain/monitor/log-filters'
import { parseLogsMonitorState, scopeAccessKeyLogFilters } from '@shared/routing/logs-route'
import { pagePath } from '@shared/routing/page-routes'

export interface LogsViewRoute {
  pathname: string
  logsPath: string
  invalidAffinityKey: string | undefined
  appliedFilters: RequestLogFilters
  routeState: ReturnType<typeof parseLogsMonitorState>
  selectedRequestID: string | undefined
  advancedOpen: boolean
  currentCursor: string | undefined
  currentPage: number
}

export function useLogsViewRoute(isAccessKey: boolean): LogsViewRoute {
  const rawSearch = useRouterState({
    select: (state) => state.location.search as Record<string, unknown>,
  })
  const pathname = useRouterState({ select: (state) => state.location.pathname })

  const appliedFilterState = useMemo(() => parseAppliedLogFilterState(rawSearch), [rawSearch])
  const invalidAffinityKey = isAccessKey ? undefined : appliedFilterState.invalidAffinityKey
  const appliedFilters = useMemo(
    () =>
      isAccessKey
        ? scopeAccessKeyLogFilters(appliedFilterState.filters)
        : appliedFilterState.filters,
    [appliedFilterState, isAccessKey],
  )
  const routeState = useMemo(() => parseLogsMonitorState(rawSearch), [rawSearch])

  return {
    pathname,
    logsPath: pagePath('logs'),
    invalidAffinityKey,
    appliedFilters,
    routeState,
    selectedRequestID: routeState.selectedRequestID,
    advancedOpen: routeState.filtersOpen,
    currentCursor: routeState.cursorHistory.at(-1),
    currentPage: routeState.cursorHistory.length + 1,
  }
}
