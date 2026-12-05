import * as stylex from '@stylexjs/stylex'
import { Banner, Button, EmptyState, Skeleton } from '@astryxdesign/core'
import { Search, TriangleAlert } from 'lucide-react'

import type { AccessKeyOptionDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  RequestLogFilters,
  RequestLogItemDto,
  RequestLogFacetsDto,
  RequestLogPageSize,
} from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import { createLogFilterDraft, type LogFilterDraft, type LogFilterErrors } from '@shared/domain/monitor/log-filters'

import { ContentPanel } from '../../components/ContentPanel'
import { LogDetailDrawer } from './LogDetailDrawer'
import { LogsFilterForm, type AppliedChip } from './LogsFilterForm'
import { LogsPagination } from './LogsPagination'
import { LogsTable } from './LogsTable'
import { styles } from './logs-view.styles'

interface LogsViewContentProps {
  t: (id: MessageId, values?: Record<string, string | number>) => string
  draft: LogFilterDraft
  appliedFilters: RequestLogFilters
  filterErrors: LogFilterErrors
  facetsQuery: { data?: RequestLogFacetsDto; isError: boolean }
  channelsQuery: { data?: { items: ChannelDto[] }; isError: boolean }
  accessKeyOptionsQuery: { data?: AccessKeyOptionDto[]; isError: boolean }
  appliedChips: AppliedChip[]
  advancedCount: number
  advancedOpen: boolean
  isAccessKey: boolean
  setAdvancedOpen: (open: boolean) => void
  updateDraftField: (field: keyof LogFilterDraft, value: string) => void
  applyFacet: (field: 'group_id' | 'client_model', value: string) => void
  removeFilter: (key: string) => void
  applyFilters: () => void
  resetFilters: () => void
  optionsPartiallyFailed: boolean
  invalidAffinityKey: string | undefined
  logsRefreshing: boolean
  listBlocked: boolean
  logsQuery: { isPending: boolean; isError: boolean; data?: { items: RequestLogItemDto[]; next_cursor?: string | null } }
  loading: { initial: boolean; transition: boolean; rows: number }
  skeletonRows: number
  currentPage: number
  paginationBusy: boolean
  refreshLogs: () => void
  setPageSize: (size: RequestLogPageSize) => void
  previousPage: () => void
  nextPage: () => void
  channelsByID: Record<string, ChannelDto>
  groupNames: Record<number, string>
  groupProviderUrls: Record<number, string>
  groupsQuery: { isSuccess: boolean }
  groupsLoaded: boolean
  logs: readonly RequestLogItemDto[]
  selectedRequestID: string | undefined
  detailClosing: boolean
  setDetailOpen: (id: string | undefined, open: boolean) => void
  hasNonTimeFilters: boolean
  routeState: { cursorHistory: string[] }
  filterByGroup: (groupID: number) => void
  filterByCredential: (credentialID: number) => void
  filterByClientModel: (clientModel: string) => void
  filterByAffinityKey: (affinityKey: string | null) => void
}

export function LogsViewContent({
  t,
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
  setAdvancedOpen,
  updateDraftField,
  applyFacet,
  removeFilter,
  applyFilters,
  resetFilters,
  optionsPartiallyFailed,
  invalidAffinityKey,
  logsRefreshing,
  listBlocked,
  logsQuery,
  loading,
  skeletonRows,
  currentPage,
  paginationBusy,
  refreshLogs,
  setPageSize,
  previousPage,
  nextPage,
  channelsByID,
  groupNames,
  groupProviderUrls,
  groupsQuery,
  logs,
  selectedRequestID,
  detailClosing,
  setDetailOpen,
  hasNonTimeFilters,
  routeState,
  filterByGroup,
  filterByCredential,
  filterByClientModel,
  filterByAffinityKey,
}: LogsViewContentProps) {
  return (
    <section {...stylex.props(styles.page)} aria-labelledby="logs-title">
      <div {...stylex.props(styles.sheet)} data-testid="logs-tab">
        <h1 id="logs-title" data-shell-page-title {...stylex.props(styles.title)}>
          {t('shell.logs')}
        </h1>

        <LogsFilterForm
          draft={draft}
          appliedDraft={createLogFilterDraft(appliedFilters)}
          errors={filterErrors}
          facets={facetsQuery.data}
          channels={channelsQuery.data?.items ?? []}
          accessKeys={accessKeyOptionsQuery.data ?? []}
          facetsFailed={facetsQuery.isError}
          channelsFailed={channelsQuery.isError}
          accessKeysFailed={accessKeyOptionsQuery.isError}
          appliedChips={appliedChips}
          advancedCount={advancedCount}
          advancedOpen={advancedOpen}
          selfScoped={isAccessKey}
          onAdvancedOpenChange={setAdvancedOpen}
          onUpdateField={updateDraftField}
          onApplyFacet={applyFacet}
          onRemoveFilter={removeFilter}
          onApply={() => void applyFilters()}
          onReset={() => void resetFilters()}
        />

        {optionsPartiallyFailed && (
          <Banner status="warning" title={t('monitor.logs.options.partialFailed')} />
        )}

        <span aria-live="polite" {...stylex.props(styles.refreshing)}>
          {logsRefreshing ? t('monitor.logs.loading') : ''}
        </span>

        {!listBlocked && (
          <ContentPanel unframedCards>
            {logsQuery.isPending || loading.initial ? (
              <div
                role="status"
                aria-label={t('monitor.logs.loading')}
                {...stylex.props(styles.skeleton)}
              >
                {Array.from({ length: appliedFilters.limit ?? 20 }, (_, index) => (
                  <Skeleton key={index} height={52} radius={2} />
                ))}
              </div>
            ) : logsQuery.isError && !logsQuery.data ? (
              <div role="alert" {...stylex.props(styles.state)}>
                <EmptyState
                  title={t('monitor.logs.loadFailed')}
                  icon={<TriangleAlert size={20} aria-hidden />}
                  actions={
                    <Button
                      variant="secondary"
                      size="sm"
                      label={t('common.retry')}
                      onClick={() => void refreshLogs()}
                    />
                  }
                />
              </div>
            ) : logsQuery.data ? (
              <>
                {logsQuery.isError && (
                  <Banner
                    status="warning"
                    title={t('monitor.logs.stale')}
                    endContent={
                      <Button
                        variant="secondary"
                        size="sm"
                        label={t('common.retry')}
                        onClick={() => void refreshLogs()}
                      />
                    }
                  />
                )}
                {loading.transition ? (
                  <div
                    role="status"
                    aria-label={t('monitor.logs.loading')}
                    {...stylex.props(styles.skeleton)}
                  >
                    {Array.from({ length: skeletonRows }, (_, index) => (
                      <Skeleton key={index} height={52} radius={2} />
                    ))}
                  </div>
                ) : (
                  <>
                    {logs.length > 0 ? (
                      <LogsTable
                        logs={logs}
                        isAccessKey={isAccessKey}
                        groupNames={groupNames}
                        groupProviderUrls={groupProviderUrls}
                        groupsLoaded={groupsQuery.isSuccess}
                        channelsByID={channelsByID}
                        onFilterGroup={filterByGroup}
                        onFilterCredential={filterByCredential}
                        onFilterClientModel={filterByClientModel}
                        onFilterAffinityKey={filterByAffinityKey}
                        onOpenDetail={(id) => void setDetailOpen(id, true)}
                      />
                    ) : (
                      <EmptyState
                        title={t(
                          hasNonTimeFilters
                            ? 'monitor.logs.empty.filteredTitle'
                            : 'monitor.logs.empty.title',
                        )}
                        description={t(
                          hasNonTimeFilters
                            ? 'monitor.logs.empty.filteredDescription'
                            : 'monitor.logs.empty.description',
                        )}
                        icon={<Search size={20} aria-hidden />}
                      />
                    )}
                    <LogsPagination
                      page={currentPage}
                      pageSize={appliedFilters.limit ?? 20}
                      resultCount={logs.length}
                      hasPrevious={routeState.cursorHistory.length > 0}
                      hasNext={Boolean(logsQuery.data.next_cursor)}
                      busy={paginationBusy}
                      onPrevious={previousPage}
                      onNext={nextPage}
                      onPageSize={setPageSize}
                    />
                  </>
                )}
              </>
            ) : null}
          </ContentPanel>
        )}

        <LogDetailDrawer
          open={Boolean(selectedRequestID) && !detailClosing && invalidAffinityKey === undefined}
          requestId={invalidAffinityKey === undefined ? selectedRequestID : undefined}
          selfScoped={isAccessKey}
          groupNames={groupNames}
          groupsLoaded={groupsQuery.isSuccess}
          providerUrls={groupProviderUrls}
          channels={channelsByID}
          onOpenChange={(open: boolean) => {
            if (!open) void setDetailOpen(undefined, false)
          }}
        />
      </div>
    </section>
  )
}
