import * as stylex from '@stylexjs/stylex'
import { Banner, Button, EmptyState, Skeleton, TabList, Tab, Icon, Text } from '@astryxdesign/core'
import { Database, TriangleAlert } from 'lucide-react'
import { useId, useState, type JSX } from 'react'

import type { GroupOptionDto } from '@shared/control/types'
import type {
  UsageFilters,
  UsageReportDto,
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
} from '@shared/control/resources/usage'
import type { useT } from '../../app/i18n'
import { ContentPanel } from '../../components/ContentPanel'
import { CostIntegrityNotice } from '../../components/CostIntegrityNotice'
import { UsageBreakdownTable } from './UsageBreakdownTable'

import { AffinityComparison } from './AffinityComparison'
const styles = stylex.create({
  root: { display: 'grid', minWidth: 0, gap: '22px' },
  refreshing: { color: 'var(--color-text-faint)', fontSize: 'var(--text-label-xs)' },
  skeleton: { display: 'grid', gap: 'var(--space-2)' },
  section: { display: 'grid', minWidth: 0, gap: '12px' },
})

export function UsageTabContent({
  groupId,
  filters,
  selfScoped = false,
  t,
  loading,
  refreshing,
  filterBar,
  optionsFailed,
  error,
  report,
  groups,
  sort,
  sortDirection,
  onPage,
  onPageSize,
  onSort,
  onRetry,
}: {
  t: ReturnType<typeof useT>
  loading: boolean
  filterBar: JSX.Element
  optionsFailed: boolean
  refreshing: boolean
  error: boolean
  report: UsageReportDto | undefined
  groupId: number | undefined
  filters?: UsageFilters
  selfScoped?: boolean
  groups: GroupOptionDto[]
  sort: UsageBreakdownSort
  sortDirection: UsageBreakdownSortDirection
  onPage: (page: number) => void
  onPageSize: (size: 20 | 50 | 100) => void
  onSort: (sort: UsageBreakdownSort, direction: UsageBreakdownSortDirection) => void
  onRetry: () => void
}): JSX.Element {
  const [view, setView] = useState('details')
  const id = useId()
  const [direction, setDirection] = useState<UsageBreakdownSortDirection>()
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.root}>
      {refreshing && (
        <Text as="span" type="inherit" aria-live="polite" xstyle={styles.refreshing}>
          {t('monitor.usage.loading')}
        </Text>
      )}
      {filterBar}
      <ContentPanel>
        {loading ? (
          <Text as="div" type="inherit" display="block" xstyle={styles.skeleton} aria-label={t('monitor.usage.loading')}>
            <Skeleton height={38} radius={2} />
            <Skeleton height={320} radius={2} />
          </Text>
        ) : error && !report ? (
          <Text as="div" type="inherit" display="block" role="alert">
            <EmptyState
              title={t('monitor.usage.loadFailed')}
              icon={<Icon icon={TriangleAlert} size="md" />}
              actions={
                <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
              }
            />
          </Text>
        ) : report ? (
          <>
            {error && (
              <Banner
                status="warning"
                title={t('monitor.usage.stale')}
                endContent={
                  <Button
                    variant="secondary"
                    size="sm"
                    label={t('common.retry')}
                    onClick={onRetry}
                  />
                }
              />
            )}
            {optionsFailed && (
              <Banner status="warning" title={t('monitor.usage.options.partialFailed')} />
            )}
            <TabList
              role="tablist"
              aria-label={t('monitor.usage.views')}
              value={view}
              onChange={setView}
            >
              <Tab
                value="details"
                label={t('monitor.usage.detailsTitle')}
                panelId={id + '-details'}
              />
              <Tab
                value="affinity"
                label={t('monitor.usage.affinityTitle')}
                panelId={id + '-affinity'}
              />
            </TabList>
            <Text as="div" type="inherit" display="block"
              id={id + '-affinity'}
              role="tabpanel"
              aria-label={t('monitor.usage.affinityTitle')}
              hidden={view !== 'affinity'}
            >
              {view === 'affinity' && (
                <AffinityComparison
                  report={report}
                  groupId={groupId}
                  groups={groups}
                  direction={direction}
                  onDirection={setDirection}
                />
              )}
            </Text>
            <Text as="div" type="inherit" display="block"
              id={id + '-details'}
              role="tabpanel"
              aria-label={t('monitor.usage.detailsTitle')}
              hidden={view !== 'details'}
            >
              {view === 'details' && (
                <UsageDetails
                  {...{
                    report,
                    filters,
                    selfScoped,
                    t,
                    groups,
                    sort,
                    sortDirection,
                    onPage,
                    onPageSize,
                    onSort,
                  }}
                />
              )}
            </Text>
          </>
        ) : null}
      </ContentPanel>
    </Text>
  )
}

function UsageDetails({
  report,
  filters,
  selfScoped,
  t,
  groups,
  sort,
  sortDirection,
  onPage,
  onPageSize,
  onSort,
}: Pick<
  Parameters<typeof UsageTabContent>[0],
  | 't'
  | 'groups'
  | 'filters'
  | 'selfScoped'
  | 'sort'
  | 'sortDirection'
  | 'onPage'
  | 'onPageSize'
  | 'onSort'
> & { report: UsageReportDto }) {
  const hasData = report.breakdown.pagination.total_items > 0
  const baseLogFilters = {
    from_ms: report.from_ms,
    to_ms: report.to_ms,
    group_id: filters?.group_id,
    channel_id: filters?.channel_id,
    credential_id: filters?.credential_id,
    client_model: filters?.client_model,
    upstream_model: filters?.upstream_model,
  }
  return !hasData ? (
    <EmptyState
      title={t('monitor.usage.empty.title')}
      description={t('monitor.usage.empty.description')}
      icon={<Icon icon={Database} size="md" />}
    />
  ) : (
    <section {...stylex.props(styles.section)} aria-label={t('monitor.usage.breakdown.caption')}>
      <CostIntegrityNotice
        counts={report.breakdown.total}
        baseFilters={baseLogFilters}
        selfScoped={selfScoped}
      />
      <UsageBreakdownTable
        breakdown={report.breakdown}
        fromMS={report.from_ms}
        toMS={report.to_ms}
        bucketWidthMS={report.bucket_width_ms}
        filters={filters}
        selfScoped={selfScoped}
        groups={groups}
        sort={sort}
        sortDirection={sortDirection}
        onPage={onPage}
        onPageSize={onPageSize}
        onSort={onSort}
      />
    </section>
  )
}
