import { useRouter } from '@tanstack/react-router'
import { useSyncExternalStore } from 'react'

import type { RequestLogFilters } from '@shared/control/resources/request-logs'
import { serializeAppliedLogFilters, type LogFilterDraft } from '@shared/domain/monitor/log-filters'

import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { LogsViewContent } from './logs-view-content'
import { bindLogFilters } from './logs-view-filters'
import { commitLogFilters } from './logs-view-commit'
import { useLogsViewNavigation } from './logs-view-navigation'
import { useLogsViewState } from './logs-view-state'
import { useLogsViewData } from './logs-view-data'
import { useLogsViewDerivations } from './logs-view-derivations'
import { useLogsViewRefresh } from './logs-view-refresh'
import { useLogsViewRoute } from './logs-view-route'

export function LogsView() {
  const t = useT()
  const { apiClient, authSession } = useAppServices()
  const sessionState = useSyncExternalStore(authSession.subscribe, authSession.getState)
  const isAccessKey = sessionState.principalType === 'access_key'
  const router = useRouter()
  const navigateLogs = useLogsViewNavigation()
  const {
    pathname,
    logsPath,
    invalidAffinityKey,
    appliedFilters,
    routeState,
    selectedRequestID,
    advancedOpen,
    currentCursor,
    currentPage,
  } = useLogsViewRoute(isAccessKey)

  const {
    detailClosingState: [detailClosing, setDetailClosing],
    paginationPendingState: [paginationPending, setPaginationPending],
    pageTransitionOriginState: [pageTransitionOrigin, setPageTransitionOrigin],
    draft,
    setDraft,
    preserveDraftForState: [preserveDraftFor, setPreserveDraftFor],
    filterErrors,
    setFilterErrors,
    detailFocusTimerRef,
    pendingDetailNavRef,
  } = useLogsViewState({ invalidAffinityKey, appliedFilters, routeState })

  const filterSignature = JSON.stringify([
    serializeAppliedLogFilters(appliedFilters),
    invalidAffinityKey,
  ])
  const {
    groupsQuery,
    facetsQuery,
    channelsQuery,
    accessKeyOptionsQuery,
    logsQuery,
    logs,
    loading,
    logsRefreshing,
    paginationBusy,
  } = useLogsViewData({
    apiClient: apiClient,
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
  })
  const {
    groupNames,
    groupProviderUrls,
    channelsByID,
    advancedCount,
    hasNonTimeFilters,
    appliedChips,
  } = useLogsViewDerivations({
    t,
    isAccessKey,
    appliedFilters,
    groupsData: groupsQuery.data,
    channelsData: channelsQuery.data,
    accessKeyOptionsData: accessKeyOptionsQuery.data,
  })

  const refreshLogs = useLogsViewRefresh({
    invalidAffinityKey,
    isAccessKey,
    logsQuery,
    facetsQuery,
  })

  function updateDraftField(field: keyof LogFilterDraft, value: string): void {
    setDraft((prev) => ({ ...prev, [field]: value }))
  }

  function commitFilters(filters: RequestLogFilters): Promise<void> {
    return commitLogFilters({
      filters,
      router,
      isAccessKey,
      pendingDetailNavRef,
      setPreserveDraftFor,
      setDraft,
      setFilterErrors,
      refreshLogs,
      navigateLogs,
    })
  }

  const {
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
  } = bindLogFilters({
    t,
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
  })
  const optionsPartiallyFailed =
    !isAccessKey &&
    (groupsQuery.isError ||
      facetsQuery.isError ||
      channelsQuery.isError ||
      accessKeyOptionsQuery.isError)
  const listBlocked = invalidAffinityKey !== undefined
  const skeletonRows = loading.rows

  return (
    <LogsViewContent
      t={t}
      draft={draft}
      appliedFilters={appliedFilters}
      filterErrors={filterErrors}
      facetsQuery={facetsQuery}
      channelsQuery={channelsQuery}
      accessKeyOptionsQuery={accessKeyOptionsQuery}
      appliedChips={appliedChips}
      advancedCount={advancedCount}
      advancedOpen={advancedOpen}
      isAccessKey={isAccessKey}
      setAdvancedOpen={setAdvancedOpen}
      updateDraftField={updateDraftField}
      applyFacet={applyFacet}
      removeFilter={removeFilter}
      applyFilters={() => void applyFilters()}
      resetFilters={() => void resetFilters()}
      optionsPartiallyFailed={optionsPartiallyFailed}
      invalidAffinityKey={invalidAffinityKey}
      logsRefreshing={logsRefreshing}
      listBlocked={listBlocked}
      logsQuery={logsQuery}
      loading={loading}
      skeletonRows={skeletonRows}
      currentPage={currentPage}
      paginationBusy={paginationBusy}
      refreshLogs={() => void refreshLogs()}
      setPageSize={setPageSize}
      previousPage={previousPage}
      nextPage={nextPage}
      channelsByID={channelsByID}
      groupNames={groupNames}
      groupProviderUrls={groupProviderUrls}
      groupsQuery={groupsQuery}
      groupsLoaded={groupsQuery.isSuccess}
      hasNonTimeFilters={hasNonTimeFilters}
      logs={logs}
      selectedRequestID={selectedRequestID}
      detailClosing={detailClosing}
      setDetailOpen={(id, open) => void setDetailOpen(id, open)}
      filterByGroup={filterByGroup}
      filterByCredential={filterByCredential}
      filterByClientModel={filterByClientModel}
      filterByAffinityKey={filterByAffinityKey}
    />
  )
}
