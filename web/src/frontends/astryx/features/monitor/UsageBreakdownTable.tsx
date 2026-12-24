import * as stylex from '@stylexjs/stylex'
import { Collapsible, Pagination, VStack, Stack, Text, Tooltip } from '@astryxdesign/core'
import { UsageTable, type UsageColumn } from './UsageTable'
import { useIntl } from 'react-intl'

import type { GroupOptionDto } from '@shared/control/types'
import {
  type UsageAggregateDto,
  type UsageBreakdownDto,
  type UsageBreakdownPageSize,
  type UsageBreakdownRowDto,
  type UsageBreakdownSort,
  type UsageBreakdownSortDirection,
  type UsageFilters,
} from '@shared/control/resources/usage'
import { formatEstimatedCost, formatInteger, formatPercent, formatTokens } from '@shared/lib/format'

import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { CostIntegrityRowValue } from '../../components/CostIntegrityNotice'

const styles = stylex.create({
  groupLink: {
    textDecorationLine: 'underline',
    textUnderlineOffset: 3,
  },
  historySummary: { cursor: 'pointer', listStyle: 'none' },
  srOnly: {
    position: 'absolute',
    width: 1,
    height: 1,
    padding: 0,
    margin: -1,
    overflow: 'hidden',
    clipPath: 'inset(50%)',
    whiteSpace: 'nowrap',
    borderWidth: 0,
  },
  historyBars: { display: 'flex', gap: 2, alignItems: 'center', minHeight: 24 },
  historyBar: {
    width: 5,
    height: 16,
    borderRadius: 'var(--radius-full)',
    backgroundColor: 'var(--color-border-control)',
  },
  historySuccess: { backgroundColor: 'var(--color-success)' },
  historyPartial: { backgroundColor: 'var(--color-warning)' },
  historyFailure: { backgroundColor: 'var(--color-danger)' },
  historyList: {
    paddingInlineStart: 16,
    lineHeight: 1.6,
    fontWeight: 400,
    maxHeight: 160,
    width: 'min(320px, calc(100vw - 80px))',
    boxSizing: 'border-box',
    overflowY: 'auto',
    whiteSpace: 'normal',
  },
})

interface BreakdownColumn extends UsageColumn<UsageBreakdownRowDto> {
  adminOnly?: boolean
  total: (breakdown: UsageBreakdownDto) => string
}

function useBreakdownColumns({
  breakdown,
  fromMS,
  toMS,
  bucketWidthMS,
  filters,
  selfScoped,
  groups,
}: {
  breakdown: UsageBreakdownDto
  fromMS: number
  toMS: number
  bucketWidthMS: number
  filters?: UsageFilters
  selfScoped?: boolean
  groups: GroupOptionDto[]
}) {
  const intl = useIntl()
  const t = useT()
  const locale = intl.locale
  const isAdmin = breakdown.scope === 'admin'

  function rowKey(row: UsageBreakdownRowDto): string {
    return JSON.stringify([
      breakdown.scope,
      row.model,
      row.client_model,
      row.group_id ?? null,
      row.channel_id ?? null,
    ])
  }

  function groupName(row: UsageBreakdownRowDto): string {
    if (row.group_id === undefined) return '—'
    return (
      groups.find((group) => group.id === row.group_id)?.name ??
      t('monitor.usage.filters.deletedOrUnknown', { id: row.group_id })
    )
  }
  function averageSeconds(totalMs: number, sampleCount: number): string {
    if (sampleCount === 0) return '—'
    return `${intl.formatNumber(totalMs / (sampleCount * 1000), {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })} s`
  }

  function averageDuration(aggregate: UsageAggregateDto): string {
    return averageSeconds(aggregate.duration_ms_total, aggregate.duration_sample_count)
  }

  function averageFirstResponse(aggregate: UsageAggregateDto): string {
    return averageSeconds(aggregate.first_response_ms_total, aggregate.first_response_sample_count)
  }

  function successRate(aggregate: UsageAggregateDto): string {
    return formatPercent(aggregate.success_count, aggregate.request_count, locale)
  }

  function cacheRate(row: UsageBreakdownRowDto): string {
    const inputTokens = row.uncached_input_tokens + row.cache_read_tokens
    return inputTokens === 0 ? '—' : formatPercent(row.cache_read_tokens, inputTokens, locale)
  }

  const showsThinkingTokens = breakdown.rows.some((row) => row.thinking_tokens !== undefined)

  const columns: BreakdownColumn[] = [
    {
      key: 'client_model',
      sortKey: 'client_model',
      labelId: 'monitor.usage.breakdown.columns.clientModel',
      identity: true,
      numeric: false,
      cell: (row) => row.client_model ?? t('monitor.usage.breakdown.unknownModel'),
      total: () => '—',
    },
    {
      key: 'model',
      labelId: 'monitor.usage.breakdown.columns.model',
      sortKey: 'model',
      identity: true,
      cell: (row) => row.model,
      total: () => t('monitor.usage.breakdown.total'),
    },
    {
      key: 'history',
      labelId: 'monitor.usage.breakdown.columns.history',
      numeric: false,
      cell: (row) => {
        if (row.history === undefined) return '—'
        const points = new Map(row.history.map((point) => [point.bucket_start_ms, point]))
        const buckets = Array.from({ length: (toMS - fromMS) / bucketWidthMS }, (_, i) => {
          const start = fromMS + i * bucketWidthMS
          const point = points.get(start)
          const requests = point?.request_count ?? 0
          const successes = point?.success_count ?? 0
          const time = `${intl.formatDate(start, { dateStyle: 'short', timeStyle: 'short' })} – ${intl.formatDate(start + bucketWidthMS, { dateStyle: 'short', timeStyle: 'short' })}`
          const value =
            requests === 0
              ? t('monitor.usage.breakdown.historyEmpty')
              : t('monitor.usage.breakdown.historyCounts', {
                  success: formatInteger(successes, locale),
                  total: formatInteger(requests, locale),
                  rate: formatPercent(successes, requests, locale),
                })
          return { start, requests, successes, label: `${time}: ${value}` }
        })
        const historyLabel = [
          `${t('monitor.usage.breakdown.history')}: ${row.model}`,
          `${t('monitor.usage.breakdown.columns.clientModel')}: ${row.client_model ?? t('monitor.usage.breakdown.unknownModel')}`,
          ...(isAdmin
            ? [
                `${t('monitor.usage.breakdown.columns.group')}: ${groupName(row)} (#${row.group_id})`,
                `${t('monitor.usage.breakdown.columns.channel')}: ${row.channel_id}`,
              ]
            : []),
        ].join('; ')
        return (
          <Collapsible
            data-testid="usage-history"
            defaultIsOpen={false}
            trigger={
              <Text as="span" type="inherit" xstyle={styles.historySummary}>
                <Text as="span" type="inherit" xstyle={styles.srOnly}>{historyLabel}</Text>
                <Text as="span" type="inherit" xstyle={styles.historyBars} aria-hidden="true">
                  {buckets.map((bucket) => (
                    <Tooltip key={bucket.start} content={bucket.label}>
                      <Stack
                        as="span"
                        xstyle={[
                          styles.historyBar,
                          bucket.requests > 0 &&
                            bucket.successes === bucket.requests &&
                            styles.historySuccess,
                          bucket.requests > 0 &&
                            bucket.successes > 0 &&
                            bucket.successes < bucket.requests &&
                            styles.historyPartial,
                          bucket.requests > 0 && bucket.successes === 0 && styles.historyFailure,
                        ]}
                      />
                    </Tooltip>
                  ))}
                </Text>
              </Text>
            }
          >
            <VStack
              as="ul"
              xstyle={styles.historyList}
              tabIndex={0}
              aria-label={t('monitor.usage.breakdown.history')}
            >
              {[...buckets].reverse().map((bucket) => (
                <VStack as="li" key={bucket.start}>
                  {bucket.label}
                </VStack>
              ))}
            </VStack>
          </Collapsible>
        )
      },
      total: () => '—',
    },
    {
      key: 'group',
      labelId: 'monitor.usage.breakdown.columns.group',
      sortKey: 'group',
      adminOnly: true,
      cell: (row) => {
        const knownGroup = groups.find((group) => group.id === row.group_id)
        if (knownGroup === undefined || row.group_id === undefined) return groupName(row)
        return (
          <RouteLink to={`/groups/${row.group_id}`} {...stylex.props(styles.groupLink)}>
            {knownGroup.name}
          </RouteLink>
        )
      },
      total: () => '—',
    },

    {
      key: 'attempts',
      sortKey: 'attempt_count',
      labelId: 'monitor.usage.breakdown.columns.attempts',
      cell: (row) => formatInteger(row.attempt_count, locale),
      total: (data) => formatInteger(data.attempt_total.attempt_count, locale),
    },
    {
      key: 'attemptFailures',
      sortKey: 'attempt_failure_count',
      labelId: 'monitor.usage.breakdown.columns.attemptFailures',
      cell: (row) => formatInteger(row.attempt_failure_count, locale),
      total: (data) => formatInteger(data.attempt_total.attempt_failure_count, locale),
    },
    {
      key: 'normalAttempts',
      sortKey: 'normal_attempt_count',
      labelId: 'monitor.usage.breakdown.columns.normalAttempts',
      cell: (row) => formatInteger(row.normal_attempt_count, locale),
      total: (data) => formatInteger(data.attempt_total.normal_attempt_count, locale),
    },
    {
      key: 'slowAttempts',
      sortKey: 'slow_attempt_count',
      labelId: 'monitor.usage.breakdown.columns.slowAttempts',
      cell: (row) => formatInteger(row.slow_attempt_count, locale),
      total: (data) => formatInteger(data.attempt_total.slow_attempt_count, locale),
    },
    {
      key: 'faultyAttempts',
      sortKey: 'faulty_attempt_count',
      labelId: 'monitor.usage.breakdown.columns.faultyAttempts',
      cell: (row) => formatInteger(row.faulty_attempt_count, locale),
      total: (data) => formatInteger(data.attempt_total.faulty_attempt_count, locale),
    },
    {
      key: 'success_rate',
      labelId: 'monitor.usage.breakdown.columns.successRate',
      sortKey: 'success_rate',
      cell: (row) => successRate(row),
      total: (data) => successRate(data.total),
      primary: true,
    },
    {
      key: 'average_duration_ms',
      labelId: 'monitor.usage.breakdown.columns.averageDuration',
      sortKey: 'average_duration_ms',
      cell: (row) => averageDuration(row),
      total: (data) => averageDuration(data.total),
    },
    {
      key: 'average_first_response_ms',
      labelId: 'monitor.usage.breakdown.columns.averageFirstResponse',
      sortKey: 'average_first_response_ms',
      cell: (row) => averageFirstResponse(row),
      total: (data) => averageFirstResponse(data.total),
    },
    {
      key: 'cache_rate',
      labelId: 'monitor.usage.breakdown.columns.cacheRate',
      sortKey: 'cache_rate',
      cell: (row) => cacheRate(row),
      total: () => '—',
    },
    {
      // aislop-ignore-next-line ai-slop/hardcoded-id -- Stable column key, not a deployment ID.
      key: 'token_efficiency',
      labelId: 'monitor.usage.breakdown.columns.tokenEfficiency',
      // aislop-ignore-next-line ai-slop/hardcoded-id -- Stable sort wire value, not a deployment ID.
      sortKey: 'token_efficiency',
      cell: (row) => {
        const {
          success_output_tokens,
          success_duration_ms_total,
          success_efficiency_sample_count,
          success_count,
        } = row
        if (
          success_count === 0 ||
          success_efficiency_sample_count !== success_count ||
          success_output_tokens <= 0 ||
          success_duration_ms_total <= 0
        )
          return '—'
        return `${intl.formatNumber((success_output_tokens * 1000) / success_duration_ms_total, {
          maximumFractionDigits: 1,
        })} /s`
      },
      total: () => '—',
    },
    ...(showsThinkingTokens
      ? [
          {
            key: 'thinking_tokens',
            labelId: 'monitor.usage.breakdown.columns.thinkingTokens' as const,
            numeric: true,
            title: t('monitor.usage.breakdown.thinkingColumnHint'),
            cell: (row: UsageBreakdownRowDto) =>
              row.thinking_tokens === undefined ? (
                '—'
              ) : (
                <Tooltip content={formatInteger(row.thinking_tokens, locale)}>
                  <Text as="span" type="inherit">
                    {formatTokens(row.thinking_tokens, locale)}
                  </Text>
                </Tooltip>
              ),
            total: () => '—',
          },
        ]
      : []),
    {
      key: 'total_tokens',
      labelId: 'monitor.usage.columns.totalTokens',
      sortKey: 'total_tokens',
      cell: (row) => formatTokens(row.total_tokens, locale),
      total: (data) => formatTokens(data.total.total_tokens, locale),
      primary: true,
    },
    {
      key: 'estimated_cost_nano_usd',
      labelId: 'monitor.usage.columns.estimatedCost',
      sortKey: 'estimated_cost_nano_usd',
      cell: (row) => (
        <CostIntegrityRowValue
          formattedCost={formatEstimatedCost(row.estimated_cost_nano_usd, locale)}
          isZeroCost={row.estimated_cost_nano_usd === '0'}
          requestCount={row.request_count}
          counts={row}
          baseFilters={{
            from_ms: fromMS,
            to_ms: toMS,
            credential_id: filters?.credential_id,
            group_id: row.group_id ?? filters?.group_id,
            channel_id: row.channel_id ?? filters?.channel_id,
            upstream_model: row.model || filters?.upstream_model,
            client_model: row.client_model || filters?.client_model,
          }}
          selfScoped={selfScoped ?? !isAdmin}
        />
      ),
      total: (data) => formatEstimatedCost(data.total.estimated_cost_nano_usd, locale),
      primary: true,
    },
  ]
  const visibleColumns = columns.filter((column) => !column.adminOnly || isAdmin)
  return { visibleColumns, rowKey }
}

/**
 * Paginated, sortable breakdown table — classic UsageBreakdownTable.vue with
 * DataTable (editorial) + PaginationBar. Emits become `onPage`, `onPageSize`,
 * `onSort` props.
 */
export function UsageBreakdownTable({
  breakdown,
  fromMS,
  toMS,
  bucketWidthMS,
  filters,
  selfScoped,
  groups,
  sort,
  sortDirection,
  onPage,
  onPageSize,
  onSort,
}: {
  breakdown: UsageBreakdownDto
  fromMS: number
  toMS: number
  bucketWidthMS: number
  filters?: UsageFilters
  selfScoped?: boolean
  groups: GroupOptionDto[]
  sort: UsageBreakdownSort
  sortDirection: UsageBreakdownSortDirection
  onPage: (page: number) => void
  onPageSize: (pageSize: UsageBreakdownPageSize) => void
  onSort: (sort: UsageBreakdownSort, direction: UsageBreakdownSortDirection) => void
}) {
  const t = useT()
  const { visibleColumns, rowKey } = useBreakdownColumns({
    breakdown,
    fromMS,
    toMS,
    bucketWidthMS,
    filters,
    selfScoped,
    groups,
  })
  function setPage(page: number): void {
    if (page < 1 || page > breakdown.pagination.total_pages) return
    onPage(page)
  }

  function setPageSize(pageSize: number): void {
    if (pageSize === 20 || pageSize === 50 || pageSize === 100) onPageSize(pageSize)
  }

  return (
    <>
      <UsageTable
        caption={t('monitor.usage.breakdown.caption')}
        rows={breakdown.rows}
        visibleColumns={visibleColumns}
        rowKey={rowKey}
        sort={sort}
        sortDirection={sortDirection}
        onSort={onSort}
      />
      {/* PaginationBar port: compact variant renders the same prev/next +
          "N / M" arrangement; pageSizeOptions supplies the 20/50/100 picker. */}
      <Pagination
        page={breakdown.pagination.page}
        totalItems={breakdown.pagination.total_items}
        totalPages={breakdown.pagination.total_pages}
        pageSize={breakdown.pagination.page_size}
        pageSizeOptions={[20, 50, 100]}
        onPageSizeChange={setPageSize}
        onChange={setPage}
        size="sm"
        variant="compact"
        label={t('common.pagination.label')}
        data-testid="pagination-bar"
      />
    </>
  )
}
