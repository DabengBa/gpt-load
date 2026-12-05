import type { Dispatch, RefObject, SetStateAction } from 'react'

import {
  applyLogFilterDraft,
  defaultRequestLogFilters,
  serializeAppliedLogFilters,
  validateLogFilterDraft,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'
import { isValidRequestLogAffinityKey } from '@shared/domain/monitor/request-log-affinity'
import type { RequestLogFilters, RequestLogPageSize } from '@shared/control/resources/request-logs'
import { logsMonitorQuery, type LogsMonitorState } from '@shared/routing/logs-route'
import type { SharedRouteQueryRaw } from '@shared/routing/route-query'
import type { MessageId } from '@shared/i18n/message-ids'

export interface LogsViewFiltersInput {
  appliedFilters: RequestLogFilters
  routeState: LogsMonitorState
  draft: LogFilterDraft
  filterSignature: string
  paginationBusy: boolean
  invalidAffinityKey: string | undefined
  isAccessKey: boolean
  currentCursor: string | undefined
  selectedRequestID: string | undefined
  logsQuery: { data?: { next_cursor?: string | null } }
  setDraft: Dispatch<SetStateAction<LogFilterDraft>>
  setFilterErrors: Dispatch<SetStateAction<LogFilterErrors>>
  setPreserveDraftFor: Dispatch<SetStateAction<string | null>>
  setPaginationPending: Dispatch<SetStateAction<boolean>>
  setPageTransitionOrigin: Dispatch<SetStateAction<LogsMonitorState | null>>
  setDetailClosing: Dispatch<SetStateAction<boolean>>
  detailFocusTimerRef: RefObject<number | undefined>
  pendingDetailNavRef: RefObject<Promise<unknown> | undefined>
  commitFilters: (filters: RequestLogFilters) => Promise<void>
  navigateLogs: (query: SharedRouteQueryRaw, replace?: boolean) => Promise<unknown>
  t: (id: MessageId, values?: Record<string, string | number>) => string
}

export function bindLogFilters({
  appliedFilters,
  routeState,
  draft,
  filterSignature,
  paginationBusy,
  invalidAffinityKey,
  isAccessKey,
  currentCursor,
  selectedRequestID,
  logsQuery,
  setDraft,
  setFilterErrors,
  setPreserveDraftFor,
  setPaginationPending,
  setPageTransitionOrigin,
  setDetailClosing,
  detailFocusTimerRef,
  pendingDetailNavRef,
  commitFilters,
  navigateLogs,
}: LogsViewFiltersInput) {
  function applyFacet(field: 'group_id' | 'client_model', value: string): void {
    if (invalidAffinityKey !== undefined) return
    const filters = { ...appliedFilters }
    if (field === 'group_id') {
      if (value) filters.group_id = Number(value)
      else delete filters.group_id
    } else if (value) filters.client_model = value
    else delete filters.client_model
    setDraft((previous) => ({ ...previous, [field]: value }))
    const nextSignature = JSON.stringify([serializeAppliedLogFilters(filters), undefined])
    setPreserveDraftFor(nextSignature === filterSignature ? null : nextSignature)
    void navigateLogs(logsMonitorQuery(filters))
  }

  // In-place narrowing, not a jump: triage needs other requests on the same
  // dimension, and the target entity may already be deleted.
  function filterByGroup(groupID: number): void {
    void commitFilters({ ...appliedFilters, group_id: groupID })
  }
  function filterByCredential(credentialID: number): void {
    void commitFilters({ ...appliedFilters, credential_id: credentialID })
  }
  function filterByClientModel(clientModel: string): void {
    void commitFilters({ ...appliedFilters, client_model: clientModel })
  }
  function filterByAffinityKey(affinityKey: string | null): void {
    if (isAccessKey || affinityKey === null || !isValidRequestLogAffinityKey(affinityKey)) {
      return
    }
    void commitFilters({ ...appliedFilters, affinity_key: affinityKey })
  }

  async function applyFilters(): Promise<void> {
    const errors = validateLogFilterDraft(draft)
    if (invalidAffinityKey !== undefined) {
      errors.affinity_key = 'monitor.logs.errors.affinityKey'
    }
    setFilterErrors(errors)
    if (Object.keys(errors).length > 0) return
    await commitFilters({
      ...applyLogFilterDraft(draft),
      limit: appliedFilters.limit ?? 20,
    })
  }

  async function resetFilters(): Promise<void> {
    await commitFilters({
      ...defaultRequestLogFilters(),
      limit: appliedFilters.limit ?? 20,
    })
  }

  function setPageSize(pageSize: RequestLogPageSize): void {
    if (paginationBusy) return
    void commitFilters({ ...appliedFilters, limit: pageSize })
  }

  function removeFilter(key: string): void {
    const filters = { ...appliedFilters }
    delete filters[key as keyof RequestLogFilters]
    void commitFilters(filters)
  }

  function nextPage(): void {
    if (paginationBusy) return
    const cursor = logsQuery.data?.next_cursor
    if (!cursor || cursor === currentCursor) return
    if (routeState.cursorHistory.includes(cursor)) return
    setPageTransitionOrigin({ ...routeState, cursorHistory: [...routeState.cursorHistory] })
    setPaginationPending(true)
    void navigateLogs(
      logsMonitorQuery(appliedFilters, {
        filtersOpen: false,
        cursorHistory: [...routeState.cursorHistory, cursor],
      }),
    )
  }

  function previousPage(): void {
    if (paginationBusy || routeState.cursorHistory.length === 0) return
    setPageTransitionOrigin({ ...routeState, cursorHistory: [...routeState.cursorHistory] })
    setPaginationPending(true)
    void navigateLogs(
      logsMonitorQuery(appliedFilters, {
        filtersOpen: false,
        cursorHistory: routeState.cursorHistory.slice(0, -1),
      }),
    )
  }

  function setAdvancedOpen(open: boolean): void {
    void navigateLogs(
      logsMonitorQuery(appliedFilters, {
        ...routeState,
        filtersOpen: open,
        selectedRequestID: undefined,
      }),
    )
  }

  async function setDetailOpen(requestID: string | undefined, open: boolean): Promise<void> {
    const closingID = selectedRequestID
    setDetailClosing(!open)
    const navigation = navigateLogs(
      logsMonitorQuery(appliedFilters, {
        ...routeState,
        filtersOpen: false,
        selectedRequestID: open ? requestID : undefined,
      }),
    )
    pendingDetailNavRef.current = navigation
    try {
      await navigation
    } finally {
      if (pendingDetailNavRef.current === navigation) pendingDetailNavRef.current = undefined
    }
    if (open || !closingID) return
    window.clearTimeout(detailFocusTimerRef.current)
    detailFocusTimerRef.current = window.setTimeout(() => {
      if (document.activeElement && document.activeElement !== document.body) return
      document.getElementById(`log-details-${closingID}`)?.focus()
    }, 30)
  }

  return {
    applyFacet,
    filterByGroup,
    filterByCredential,
    filterByClientModel,
    filterByAffinityKey,
    applyFilters,
    resetFilters,
    setPageSize,
    removeFilter,
    nextPage,
    previousPage,
    setAdvancedOpen,
    setDetailOpen,
  }
}

export function useLogFilters(input: LogsViewFiltersInput) {
  return bindLogFilters(input)
}
