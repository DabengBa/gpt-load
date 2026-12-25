import { Banner, Heading, Stack, Text, VisuallyHidden } from '@astryxdesign/core'
import type { AccessKeyOptionDto } from '@shared/control/types'
import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  RequestLogFilters,
  RequestLogItemDto,
  RequestLogFacetsDto,
  RequestLogPageSize,
} from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import {
  createLogFilterDraft,
  type LogFilterDraft,
  type LogFilterErrors,
} from '@shared/domain/monitor/log-filters'

import { LogDetailDrawer } from './LogDetailDrawer'
import { LogsFilterForm, type AppliedChip } from './LogsFilterForm'
import { styles as tableStyles } from './logs-table.styles'
import { LogsListPanel } from './logs-view-content-parts'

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
  logsQuery: {
    isPending: boolean
    isError: boolean
    data?: { items: RequestLogItemDto[]; next_cursor?: string | null }
  }
  loading: { initial: boolean; transition: boolean; rows: number }
  skeletonRows: number
  currentPage: number
  refreshLogs: () => void
  channelsByID: Record<string, ChannelDto>
  groupNames: Record<number, string>
  groupProviderUrls: Record<number, string>
  groupsQuery: { isSuccess: boolean }
  groupsLoaded: boolean
  logs: readonly RequestLogItemDto[]
  selectedRequestID: string | undefined
  detailClosing: boolean
  setDetailOpen: (id: string | undefined, open: boolean) => void
  paginationBusy: boolean
  setPageSize: (size: RequestLogPageSize) => void
  previousPage: () => void
  nextPage: () => void
  hasNonTimeFilters: boolean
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
  refreshLogs,
  channelsByID,
  groupNames,
  groupProviderUrls,
  groupsQuery,
  logs,
  selectedRequestID,
  detailClosing,
  setDetailOpen,
  paginationBusy,
  setPageSize,
  previousPage,
  nextPage,
  hasNonTimeFilters,
  filterByGroup,
  filterByCredential,
  filterByClientModel,
  filterByAffinityKey,
}: LogsViewContentProps) {
  return (
    <Stack
      as="section"
      direction="vertical"
      width="100%"
      padding={4}
      xstyle={tableStyles.minWidthZero}
      aria-labelledby="logs-title"
    >
      <Stack direction="vertical" gap={3} width="100%" xstyle={tableStyles.minWidthZero} data-testid="logs-tab">
        <Heading level={1} id="logs-title" data-shell-page-title>
          {t('shell.logs')}
        </Heading>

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
          onApply={() => applyFilters()}
          onReset={() => resetFilters()}
        />

        {optionsPartiallyFailed && (
          <Banner status="warning" title={t('monitor.logs.options.partialFailed')} />
        )}

        <VisuallyHidden>
          <Text as="span" type="inherit" aria-live="polite">
            {logsRefreshing ? t('monitor.logs.loading') : ''}
          </Text>
        </VisuallyHidden>

        {!listBlocked && (
          <LogsListPanel
            t={t}
            logs={logs}
            loadingTransition={loading.transition}
            skeletonRows={skeletonRows}
            isAccessKey={isAccessKey}
            groupNames={groupNames}
            groupProviderUrls={groupProviderUrls}
            groupsLoaded={groupsQuery.isSuccess}
            channelsByID={channelsByID}
            filterByGroup={filterByGroup}
            filterByCredential={filterByCredential}
            filterByClientModel={filterByClientModel}
            filterByAffinityKey={filterByAffinityKey}
            openDetail={(id) => setDetailOpen(id, true)}
            currentPage={currentPage}
            pageSize={appliedFilters.limit ?? 20}
            resultCount={logs.length}
            hasNext={Boolean(logsQuery.data?.next_cursor)}
            paginationBusy={paginationBusy}
            setPageSize={setPageSize}
            previousPage={previousPage}
            nextPage={nextPage}
            hasNonTimeFilters={hasNonTimeFilters}
            logsPending={logsQuery.isPending}
            logsError={logsQuery.isError}
            logsLoaded={logsQuery.data !== undefined}
            loadingInitial={loading.initial}
            retry={() => refreshLogs()}
          />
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
            if (!open) setDetailOpen(undefined, false)
          }}
        />
      </Stack>
    </Stack>
  )
}
