import { useRouter } from '@tanstack/react-router'
import { useSyncExternalStore, type RefObject } from 'react'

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

type LogsViewFilters = ReturnType<typeof bindLogFilters>

interface BindLogsViewActionsInput {
  router: ReturnType<typeof useRouter>
  isAccessKey: boolean
  appliedFilters: RequestLogFilters
  draft: LogFilterDraft
  routeState: Parameters<typeof bindLogFilters>[0]['routeState']
  filterSignature: string
  paginationBusy: boolean
  invalidAffinityKey: string | undefined
  currentCursor: string | undefined
  selectedRequestID: string | undefined
  logsQuery: Parameters<typeof bindLogFilters>[0]['logsQuery']
  setDraft: Parameters<typeof bindLogFilters>[0]['setDraft']
  setFilterErrors: Parameters<typeof bindLogFilters>[0]['setFilterErrors']
  setPreserveDraftFor: Parameters<typeof bindLogFilters>[0]['setPreserveDraftFor']
  setPaginationPending: Parameters<typeof bindLogFilters>[0]['setPaginationPending']
  setPageTransitionOrigin: Parameters<typeof bindLogFilters>[0]['setPageTransitionOrigin']
  setDetailClosing: Parameters<typeof bindLogFilters>[0]['setDetailClosing']
  detailFocusTimerRef: RefObject<number | undefined>
  pendingDetailNavRef: RefObject<Promise<unknown> | undefined>
  refreshLogs: () => Promise<void>
  navigateLogs: ReturnType<typeof useLogsViewNavigation>
  t: ReturnType<typeof useT>
}

function bindLogsViewActions(args: BindLogsViewActionsInput): LogsViewFilters & {
  updateDraftField: (field: keyof LogFilterDraft, value: string) => void
} {
  function updateDraftField(field: keyof LogFilterDraft, value: string): void {
    args.setDraft((prev) => ({ ...prev, [field]: value }))
  }

  function commitFilters(filters: RequestLogFilters): Promise<void> {
    return commitLogFilters({
      filters,
      ...args,
    })
  }

  return {
    ...bindLogFilters({ ...args, commitFilters }),
    updateDraftField,
  }
}

interface LogsViewPresentationProps {
  draft: LogFilterDraft
  appliedFilters: RequestLogFilters
  filterErrors: ReturnType<typeof useLogsViewState>['filterErrors']
  facetsQuery: ReturnType<typeof useLogsViewData>['facetsQuery']
  channelsQuery: ReturnType<typeof useLogsViewData>['channelsQuery']
  accessKeyOptionsQuery: ReturnType<typeof useLogsViewData>['accessKeyOptionsQuery']
  appliedChips: ReturnType<typeof useLogsViewDerivations>['appliedChips']
  advancedCount: number
  advancedOpen: boolean
  isAccessKey: boolean
  invalidAffinityKey: string | undefined
  logsQuery: ReturnType<typeof useLogsViewData>['logsQuery']
  loading: ReturnType<typeof useLogsViewData>['loading']
  logs: ReturnType<typeof useLogsViewData>['logs']
  skeletonRows: number
  currentPage: number
  paginationBusy: boolean
  channelsByID: ReturnType<typeof useLogsViewDerivations>['channelsByID']
  groupNames: ReturnType<typeof useLogsViewDerivations>['groupNames']
  groupProviderUrls: ReturnType<typeof useLogsViewDerivations>['groupProviderUrls']
  groupsQuery: ReturnType<typeof useLogsViewData>['groupsQuery']
  hasNonTimeFilters: boolean
  selectedRequestID: string | undefined
  detailClosing: boolean
  optionsPartiallyFailed: boolean
  logsRefreshing: boolean
  listBlocked: boolean
  refreshLogs: () => Promise<void>
  filters: LogsViewFilters & {
    updateDraftField: (field: keyof LogFilterDraft, value: string) => void
  }
}

function LogsViewPresentation({
  draft,
  appliedFilters,
  filterErrors,
  facetsQuery,
  channelsQuery,
  accessKeyOptionsQuery,
  appliedChips,
  advancedCount,
  advancedOpen,
  isAccessKey,
  invalidAffinityKey,
  logsQuery,
  loading,
  logs,
  skeletonRows,
  currentPage,
  paginationBusy,
  channelsByID,
  groupNames,
  groupProviderUrls,
  groupsQuery,
  hasNonTimeFilters,
  selectedRequestID,
  detailClosing,
  optionsPartiallyFailed,
  logsRefreshing,
  listBlocked,
  refreshLogs,
  filters,
}: LogsViewPresentationProps) {
  const t = useT()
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
    updateDraftField,
  } = filters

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

  const optionsPartiallyFailed =
    !isAccessKey &&
    (groupsQuery.isError ||
      facetsQuery.isError ||
      channelsQuery.isError ||
      accessKeyOptionsQuery.isError)
  const listBlocked = invalidAffinityKey !== undefined
  const viewArgs = {
    router,
    isAccessKey,
    appliedFilters,
    draft,
    routeState,
    filterSignature,
    paginationBusy,
    invalidAffinityKey,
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
    refreshLogs,
    navigateLogs,
    t,
    filterErrors,
    facetsQuery,
    channelsQuery,
    accessKeyOptionsQuery,
    appliedChips,
    advancedCount,
    advancedOpen,
    loading,
    logs,
    skeletonRows: loading.rows,
    currentPage,
    channelsByID,
    groupNames,
    groupProviderUrls,
    groupsQuery,
    hasNonTimeFilters,
    detailClosing,
    optionsPartiallyFailed,
    logsRefreshing,
    listBlocked,
  }
  const filters = bindLogsViewActions(viewArgs)
  return <LogsViewPresentation {...viewArgs} filters={filters} />
}
