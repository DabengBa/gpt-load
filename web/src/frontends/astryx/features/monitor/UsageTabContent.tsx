import * as stylex from '@stylexjs/stylex'
import { Banner, Button, EmptyState, Skeleton } from '@astryxdesign/core'
import { Database, TriangleAlert } from 'lucide-react'
import { type JSX } from 'react'

import type { GroupOptionDto } from '@shared/control/types'
import type {
  UsageBreakdownSort,
  UsageBreakdownSortDirection,
} from '@shared/control/resources/usage'
import type { useT } from '../../app/i18n'
import { ContentPanel } from '../../components/ContentPanel'
import { UsageBreakdownTable } from './UsageBreakdownTable'

const styles = stylex.create({
  root: { display: 'grid', minWidth: 0, gap: '22px' },
  refreshing: { color: 'var(--color-text-faint)', fontSize: 'var(--text-label-xs)' },
  skeleton: { display: 'grid', gap: 'var(--space-2)' },
  section: { display: 'grid', minWidth: 0, gap: '12px' },
})

interface ReportShape {
  from_ms: number
  to_ms: number
  bucket_width_ms: number
  breakdown: Parameters<typeof UsageBreakdownTable>[0]['breakdown']
}

export function UsageTabContent({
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
  report: ReportShape | undefined
  groups: GroupOptionDto[]
  sort: UsageBreakdownSort
  sortDirection: UsageBreakdownSortDirection
  onPage(page: number): void
  onPageSize(size: 20 | 50 | 100): void
  onSort(sort: UsageBreakdownSort, direction: UsageBreakdownSortDirection): void
  onRetry(): void
}): JSX.Element {
  const hasData = (report?.breakdown.pagination.total_items ?? 0) > 0
  return (
    <div {...stylex.props(styles.root)}>
      {refreshing && (
        <span aria-live="polite" {...stylex.props(styles.refreshing)}>
          {t('monitor.usage.loading')}
        </span>
      )}
      {filterBar}
      <ContentPanel>
        {loading ? (
          <div {...stylex.props(styles.skeleton)} aria-label={t('monitor.usage.loading')}>
            <Skeleton height={38} radius={2} />
            <Skeleton height={320} radius={2} />
          </div>
        ) : error && !report ? (
          <div role="alert">
            <EmptyState
              title={t('monitor.usage.loadFailed')}
              icon={<TriangleAlert size={20} />}
              actions={
                <Button variant="secondary" size="sm" label={t('common.retry')} onClick={onRetry} />
              }
            />
          </div>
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
            {!hasData ? (
              <EmptyState
                title={t('monitor.usage.empty.title')}
                description={t('monitor.usage.empty.description')}
                icon={<Database size={20} aria-hidden />}
              />
            ) : (
              <section
                {...stylex.props(styles.section)}
                aria-label={t('monitor.usage.breakdown.caption')}
              >
                <UsageBreakdownTable
                  breakdown={report.breakdown}
                  fromMS={report.from_ms}
                  toMS={report.to_ms}
                  bucketWidthMS={report.bucket_width_ms}
                  groups={groups}
                  sort={sort}
                  sortDirection={sortDirection}
                  onPage={onPage}
                  onPageSize={onPageSize}
                  onSort={onSort}
                />
              </section>
            )}
          </>
        ) : null}
      </ContentPanel>
    </div>
  )
}
