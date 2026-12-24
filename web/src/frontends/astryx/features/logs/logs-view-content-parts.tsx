import { Banner, Button, EmptyState, Skeleton, Icon, Text } from '@astryxdesign/core'
import { Search, TriangleAlert } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogItemDto, RequestLogPageSize } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import { ContentPanel } from '../../components/ContentPanel'
import { LogsPagination } from './LogsPagination'
import { LogsTable } from './LogsTable'
import { styles } from './logs-view.styles'

type Translate = (id: MessageId, values?: Record<string, string | number>) => string

interface LoadingSkeletonProps {
  count: number
  t: Translate
}

function LoadingSkeleton({ count, t }: LoadingSkeletonProps) {
  return (
    <Text as="div" type="inherit" display="block" role="status" aria-label={t('monitor.logs.loading')} xstyle={styles.skeleton}>
      {Array.from({ length: count }, (_, index) => (
        <Skeleton key={index} height={52} radius={2} />
      ))}
    </Text>
  )
}

interface RetryStateProps {
  t: Translate
  onRetry: () => void
}

function LoadFailed({ t, onRetry }: RetryStateProps) {
  return (
    <Text as="div" type="inherit" display="block" role="alert" xstyle={styles.state}>
      <EmptyState
        title={t('monitor.logs.loadFailed')}
        icon={<Icon icon={TriangleAlert} size="md" />}
        actions={
          <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
        }
      />
    </Text>
  )
}

function StaleBanner({ t, onRetry }: RetryStateProps) {
  return (
    <Banner
      status="warning"
      title={t('monitor.logs.stale')}
      endContent={
        <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
      }
    />
  )
}

interface EmptyLogsStateProps {
  t: Translate
  filtered: boolean
}

function EmptyLogsState({ t, filtered }: EmptyLogsStateProps) {
  return (
    <EmptyState
      title={t(filtered ? 'monitor.logs.empty.filteredTitle' : 'monitor.logs.empty.title')}
      description={t(
        filtered ? 'monitor.logs.empty.filteredDescription' : 'monitor.logs.empty.description',
      )}
      icon={<Icon icon={Search} size="md" />}
    />
  )
}

interface ResultsProps {
  t: Translate
  logs: readonly RequestLogItemDto[]
  loadingTransition: boolean
  skeletonRows: number
  isAccessKey: boolean
  groupNames: Record<number, string>
  groupProviderUrls: Record<number, string>
  groupsLoaded: boolean
  channelsByID: Record<string, ChannelDto>
  filterByGroup: (groupID: number) => void
  filterByCredential: (credentialID: number) => void
  filterByClientModel: (clientModel: string) => void
  filterByAffinityKey: (affinityKey: string | null) => void
  openDetail: (id: string) => void
  currentPage: number
  pageSize: RequestLogPageSize
  resultCount: number
  hasNext: boolean
  paginationBusy: boolean
  setPageSize: (size: RequestLogPageSize) => void
  previousPage: () => void
  nextPage: () => void
  hasNonTimeFilters: boolean
}

function Results(props: ResultsProps) {
  if (props.loadingTransition) {
    return <LoadingSkeleton count={props.skeletonRows} t={props.t} />
  }
  return (
    <>
      {props.logs.length > 0 ? (
        <LogsTable
          logs={props.logs}
          isAccessKey={props.isAccessKey}
          groupNames={props.groupNames}
          groupProviderUrls={props.groupProviderUrls}
          groupsLoaded={props.groupsLoaded}
          channelsByID={props.channelsByID}
          onFilterGroup={props.filterByGroup}
          onFilterCredential={props.filterByCredential}
          onFilterClientModel={props.filterByClientModel}
          onFilterAffinityKey={props.filterByAffinityKey}
          onOpenDetail={props.openDetail}
        />
      ) : (
        <EmptyLogsState t={props.t} filtered={props.hasNonTimeFilters} />
      )}
      <LogsPagination
        page={props.currentPage}
        pageSize={props.pageSize}
        resultCount={props.resultCount}
        hasNext={props.hasNext}
        busy={props.paginationBusy}
        onPrevious={props.previousPage}
        onNext={props.nextPage}
        onPageSize={props.setPageSize}
      />
    </>
  )
}

interface LogsListPanelProps extends ResultsProps {
  logsPending: boolean
  logsError: boolean
  logsLoaded: boolean
  loadingInitial: boolean
  retry: () => void
}

export function LogsListPanel(props: LogsListPanelProps) {
  let content = null
  if (props.logsPending || props.loadingInitial) {
    content = <LoadingSkeleton count={props.pageSize} t={props.t} />
  } else if (props.logsError && !props.logsLoaded) {
    content = <LoadFailed t={props.t} onRetry={props.retry} />
  } else if (props.logsLoaded) {
    content = (
      <>
        {props.logsError && <StaleBanner t={props.t} onRetry={props.retry} />}
        <Results {...props} />
      </>
    )
  }
  return <ContentPanel unframedCards>{content}</ContentPanel>
}
