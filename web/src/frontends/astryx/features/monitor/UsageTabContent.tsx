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
  affinity_detail_retained?: boolean
  affinity_comparison?: Array<{
    client_model: string
    channel_id: string
    upstream_model: string
    protocol: string
    operation: string
    stream: boolean
    hit_count: number
    miss_count: number
    fallback_count: number
    hit?: {
      cache_read_tokens: number
      normalized_input_tokens: number
      priced_sample_count: number
      sample_count: number
      request_first_response_p50_ms: number | null
      final_attempt_first_response_p50_ms: number | null
    }
    routing_reuse_rate_basis_points: number | null
    cache_read_delta_basis_points: number | null
  }>
}

function percent(basisPoints: number | null | undefined): string {
  return basisPoints === null || basisPoints === undefined ? '—' : `${basisPoints / 100}%`
}

function cacheReadRatio(group: {
  hit?: { cache_read_tokens: number; normalized_input_tokens: number }
}): string {
  const hit = group.hit
  if (!hit || hit.normalized_input_tokens === 0) return '—'
  return `${Math.round((hit.cache_read_tokens / hit.normalized_input_tokens) * 10000) / 100}%`
}

function AffinityComparison({
  t,
  report,
}: {
  t: ReturnType<typeof useT>
  report: ReportShape
}): JSX.Element {
  const groups = report.affinity_comparison ?? []
  return (
    <section {...stylex.props(styles.section)} aria-label={t('monitor.usage.affinityTitle')}>
      <h2>{t('monitor.usage.affinityTitle')}</h2>
      <p>{t('monitor.usage.affinity.description')}</p>
      {!report.affinity_detail_retained || groups.length === 0 ? (
        <p>{t('monitor.usage.affinity.notRetained')}</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>{t('monitor.usage.affinity.hit')}</th>
              <th>{t('monitor.usage.affinity.miss')}</th>
              <th>{t('monitor.usage.affinity.fallback')}</th>
              <th>{t('monitor.usage.affinity.routingReuseRate')}</th>
              <th>{t('monitor.usage.affinity.cacheReadRatio')}</th>
              <th>{t('monitor.usage.affinity.firstResponse')}</th>
              <th>{t('monitor.usage.affinity.cacheReadDelta')}</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((group, index) => (
              <tr key={`${group.client_model}:${group.channel_id}:${index}`}>
                <td>{group.hit_count}</td>
                <td>{group.miss_count}</td>
                <td>{group.fallback_count}</td>
                <td>{percent(group.routing_reuse_rate_basis_points)}</td>
                <td>{cacheReadRatio(group)}</td>
                <td>
                  {group.hit?.request_first_response_p50_ms ?? '—'} /{' '}
                  {group.hit?.final_attempt_first_response_p50_ms ?? '—'}
                </td>
                <td>{percent(group.cache_read_delta_basis_points)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {groups.some((group) =>
        ['hit', 'miss', 'fallback'].some(
          (outcome) =>
            group[outcome as 'hit'] !== undefined &&
            group[outcome as 'hit']!.priced_sample_count < group[outcome as 'hit']!.sample_count,
        ),
      ) && <p>{t('monitor.usage.affinity.incompletePriceCoverage')}</p>}
    </section>
  )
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
            <AffinityComparison t={t} report={report} />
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
