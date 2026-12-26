import {
  Button,
  Collapsible,
  HStack,
  Icon,
  Pagination,
  ProgressBar,
  ScrollableArea,
  Text,
  Tooltip,
  VisuallyHidden,
  VStack,
} from '@astryxdesign/core'
import { Columns3, ExternalLink } from 'lucide-react'
import { useState } from 'react'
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

interface BreakdownColumn extends UsageColumn<UsageBreakdownRowDto> {
  adminOnly?: boolean
  detailOnly?: boolean
  total: (breakdown: UsageBreakdownDto) => string
}

interface HistoryBucket {
  start: number
  requests: number
  successes: number
  label: string
}

function HistoryPulseCell({
  buckets,
  historyLabel,
  historyTitle,
  axisStart,
  axisNow,
}: {
  buckets: HistoryBucket[]
  historyLabel: string
  historyTitle: string
  axisStart: string
  axisNow: string
}) {
  const [open, setOpen] = useState(false)
  return (
    <Collapsible
      data-testid="usage-history"
      isOpen={open}
      onOpenChange={setOpen}
      trigger={
        <VStack as="span" gap={1} align="start" data-usage-pulse="">
          <VisuallyHidden>{historyLabel}</VisuallyHidden>
          <HStack as="span" align="center" gap={0.5} data-usage-ticks="" aria-hidden="true">
            {buckets.map((bucket) => {
              const variant =
                bucket.requests === 0
                  ? 'n'
                  : bucket.successes === bucket.requests
                    ? 's'
                    : bucket.successes > 0
                      ? 'w'
                      : 'e'
              return (
                <Text
                  key={bucket.start}
                  as="span"
                  role="img"
                  aria-label={bucket.label}
                  data-usage-tick={variant}
                >
                  {''}
                </Text>
              )
            })}
          </HStack>
          <HStack as="span" align="center" justify="between" data-usage-axis="" aria-hidden="true">
            <Text as="span">{axisStart}</Text>
            <Text as="span">{axisNow}</Text>
          </HStack>
        </VStack>
      }
    >
      {open ? (
        <ScrollableArea
          height={160}
          width="min(180px, calc(100vw - 140px))"
          label={historyTitle}
        >
          <VStack as="ul" gap={1} padding={2} aria-label={historyTitle}>
            {[...buckets].reverse().map((bucket) => (
              <VStack as="li" key={bucket.start}>
                <Text as="span" type="supporting">
                  {bucket.label}
                </Text>
              </VStack>
            ))}
          </VStack>
        </ScrollableArea>
      ) : null}
    </Collapsible>
  )
}

function clientRoleTone(clientModel: string | null): 'worker' | 'leader' | 'explore' | 'default' {
  const lower = (clientModel ?? '').toLowerCase()
  if (lower.includes('worker')) return 'worker'
  if (lower.includes('leader')) return 'leader'
  if (lower.includes('explore')) return 'explore'
  return 'default'
}

function pctBucket(part: number, total: number): number {
  if (total <= 0 || part <= 0) return 0
  return Math.max(1, Math.min(20, Math.round((part / total) * 20)))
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
  const maxAttempts = Math.max(1, ...breakdown.rows.map((row) => row.attempt_count))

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
      key: 'route',
      sortKey: 'client_model',
      minWidth: 240,
      labelId: 'monitor.usage.breakdown.columns.route',
      identity: true,
      numeric: false,
      cell: (row) => {
        const clientLabel = row.client_model ?? t('monitor.usage.breakdown.unknownModel')
        const tone = clientRoleTone(row.client_model)
        const knownGroup = groups.find((group) => group.id === row.group_id)
        const slowPct = row.attempt_count > 0 ? (row.slow_attempt_count / row.attempt_count) * 100 : 0
        return (
          <VStack
            as="span"
            gap={1}
            align="start"
            data-usage-route=""
            data-usage-alert={slowPct >= 5 ? 'slow' : 'ok'}
          >
            <HStack as="span" align="center" gap={1.5} data-usage-model-chain="">
              <Text as="span" data-usage-client-chip={tone}>
                {clientLabel}
              </Text>
              <Text as="span" aria-hidden="true" data-usage-arrow="">
                →
              </Text>
              <Text as="span" data-usage-upstream="">
                {row.model}
              </Text>
            </HStack>
            {isAdmin && row.group_id !== undefined && knownGroup !== undefined ? (
              <RouteLink
                to={`/groups/${row.group_id}`}
                title={knownGroup.name}
                data-usage-group-link=""
              >
                <HStack as="span" align="center" gap={1}>
                  <Text as="span" type="supporting" color="secondary">
                    {knownGroup.name}
                  </Text>
                  <Text as="span" aria-hidden="true" data-usage-group-ext="">
                    <Icon icon={ExternalLink} size="xsm" />
                  </Text>
                </HStack>
              </RouteLink>
            ) : isAdmin ? (
              <Text as="span" type="supporting" color="secondary" data-usage-group-plain="">
                {groupName(row)}
              </Text>
            ) : null}
          </VStack>
        )
      },
      total: () => '—',
    },
    {
      key: 'history',
      minWidth: 152,
      labelId: 'monitor.usage.breakdown.columns.pulseHistory',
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
          <HistoryPulseCell
            buckets={buckets}
            historyLabel={historyLabel}
            historyTitle={t('monitor.usage.breakdown.history')}
            axisStart={t('monitor.usage.breakdown.axisStart')}
            axisNow={t('monitor.usage.breakdown.axisNow')}
          />
        )
      },
      total: () => '—',
    },
    {
      key: 'attempts',
      sortKey: 'attempt_count',
      minWidth: 86,
      labelId: 'monitor.usage.breakdown.columns.attempts',
      cell: (row) => (
        <VStack as="span" align="end" gap={1} data-usage-vol="">
          <Text as="span" data-usage-vol-num="">
            {formatInteger(row.attempt_count, locale)}
          </Text>
          <HStack as="span" data-usage-vol-track="">
            <ProgressBar
              value={row.attempt_count}
              max={maxAttempts}
              label={t('monitor.usage.breakdown.columns.attempts')}
              isLabelHidden
              variant="accent"
            />
          </HStack>
        </VStack>
      ),
      total: (data) => formatInteger(data.attempt_total.attempt_count, locale),
    },
    {
      key: 'healthDist',
      minWidth: 128,
      numeric: false,
      labelId: 'monitor.usage.breakdown.columns.healthDist',
      cell: (row) => {
        const total = row.attempt_count
        const okBucket = pctBucket(row.normal_attempt_count, total)
        const slowBucket = pctBucket(row.slow_attempt_count, total)
        const failBucket = pctBucket(row.attempt_failure_count, total)
        const slowPct = total > 0 ? (row.slow_attempt_count / total) * 100 : 0
        const isSlowHot = slowPct >= 5
        const okRate = formatPercent(row.normal_attempt_count, total, locale)
        return (
          <VStack as="span" gap={1} align="start" data-usage-dist="">
            <HStack as="span" align="center" data-usage-dist-bar="" aria-hidden="true">
              {okBucket > 0 && (
                <Text as="span" data-seg="ok" data-w={String(okBucket)}>
                  {''}
                </Text>
              )}
              {slowBucket > 0 && (
                <Text as="span" data-seg="slow" data-w={String(slowBucket)}>
                  {''}
                </Text>
              )}
              {failBucket > 0 && (
                <Text as="span" data-seg="fail" data-w={String(failBucket)}>
                  {''}
                </Text>
              )}
            </HStack>
            <Text as="span" data-usage-dist-sub={isSlowHot ? 'warn' : ''}>
              {t('monitor.usage.breakdown.healthyPct', { rate: okRate })}
              {isSlowHot ? ` · ${t('monitor.usage.breakdown.slowHotspot')}` : ''}
            </Text>
          </VStack>
        )
      },
      total: (data) =>
        formatPercent(data.attempt_total.normal_attempt_count, data.attempt_total.attempt_count, locale),
    },
    {
      key: 'normalAttempts',
      sortKey: 'normal_attempt_count',
      minWidth: 66,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.normalShort',
      cell: (row) => (
        <VStack as="span" align="end" data-usage-num-cell="">
          <Text as="span" data-usage-num={row.normal_attempt_count === 0 ? 'zero' : ''}>
            {formatInteger(row.normal_attempt_count, locale)}
          </Text>
        </VStack>
      ),
      total: (data) => formatInteger(data.attempt_total.normal_attempt_count, locale),
    },
    {
      key: 'slowAttempts',
      sortKey: 'slow_attempt_count',
      minWidth: 72,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.slowShort',
      cell: (row) => {
        const slowPct = row.attempt_count > 0 ? (row.slow_attempt_count / row.attempt_count) * 100 : 0
        const isHot = slowPct >= 5
        return (
          <VStack as="span" align="end" data-usage-num-cell="">
            <Text
              as="span"
              data-usage-num={
                row.slow_attempt_count === 0 ? 'zero' : isHot ? 'slow-hot' : 'normal'
              }
            >
              {formatInteger(row.slow_attempt_count, locale)}
            </Text>
            {row.slow_attempt_count > 0 && (
              <Text as="span" data-usage-pct={isHot ? 'slow-hot' : ''}>
                {formatPercent(row.slow_attempt_count, row.attempt_count, locale)}
              </Text>
            )}
          </VStack>
        )
      },
      total: (data) => formatInteger(data.attempt_total.slow_attempt_count, locale),
    },
    {
      key: 'attemptFailures',
      sortKey: 'attempt_failure_count',
      minWidth: 66,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.failureShort',
      cell: (row) => (
        <VStack as="span" align="end" data-usage-num-cell="">
          <Text as="span" data-usage-num={row.attempt_failure_count === 0 ? 'zero' : 'fail'}>
            {formatInteger(row.attempt_failure_count, locale)}
          </Text>
          {row.attempt_failure_count > 0 && (
            <Text as="span" data-usage-pct="fail">
              {formatPercent(row.attempt_failure_count, row.attempt_count, locale)}
            </Text>
          )}
        </VStack>
      ),
      total: (data) => formatInteger(data.attempt_total.attempt_failure_count, locale),
    },
    {
      key: 'faultyAttempts',
      sortKey: 'faulty_attempt_count',
      minWidth: 80,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.faultyAttempts',
      cell: (row) => (
        <Text as="span" data-usage-num={row.faulty_attempt_count === 0 ? 'zero' : 'fail'}>
          {formatInteger(row.faulty_attempt_count, locale)}
        </Text>
      ),
      total: (data) => formatInteger(data.attempt_total.faulty_attempt_count, locale),
    },
    {
      key: 'success_rate',
      minWidth: 78,
      labelId: 'monitor.usage.breakdown.columns.successRate',
      sortKey: 'success_rate',
      cell: (row) => successRate(row),
      total: (data) => successRate(data.total),
      primary: true,
    },
    {
      key: 'average_duration_ms',
      minWidth: 92,
      labelId: 'monitor.usage.breakdown.columns.averageDuration',
      sortKey: 'average_duration_ms',
      cell: (row) => averageDuration(row),
      total: (data) => averageDuration(data.total),
    },
    {
      key: 'average_first_response_ms',
      minWidth: 96,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.averageFirstResponse',
      sortKey: 'average_first_response_ms',
      cell: (row) => averageFirstResponse(row),
      total: (data) => averageFirstResponse(data.total),
    },
    {
      key: 'cache_rate',
      minWidth: 76,
      detailOnly: true,
      labelId: 'monitor.usage.breakdown.columns.cacheRate',
      sortKey: 'cache_rate',
      cell: (row) => cacheRate(row),
      total: () => '—',
    },
    {
      // aislop-ignore-next-line ai-slop/hardcoded-id -- Stable column key, not a deployment ID.
      key: 'token_efficiency',
      minWidth: 92,
      detailOnly: true,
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
            minWidth: 96,
            detailOnly: true,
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
      minWidth: 88,
      labelId: 'monitor.usage.columns.totalTokens',
      sortKey: 'total_tokens',
      cell: (row) => formatTokens(row.total_tokens, locale),
      total: (data) => formatTokens(data.total.total_tokens, locale),
      primary: true,
    },
    {
      key: 'estimated_cost_nano_usd',
      minWidth: 108,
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
  const allColumns = columns.filter((column) => !column.adminOnly || isAdmin)
  return { allColumns, rowKey }
}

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
  const intl = useIntl()
  const locale = intl.locale
  const [showAllColumns, setShowAllColumns] = useState(false)
  const { allColumns, rowKey } = useBreakdownColumns({
    breakdown,
    fromMS,
    toMS,
    bucketWidthMS,
    filters,
    selfScoped,
    groups,
  })
  const detailSortActive = allColumns.some(
    (column) => column.detailOnly === true && column.sortKey === sort,
  )
  const expandedColumns = showAllColumns || detailSortActive
  const coreColumnCount = allColumns.filter((column) => column.detailOnly !== true).length
  const visibleColumns = expandedColumns
    ? allColumns
    : allColumns.filter((column) => column.detailOnly !== true)
  const hasDetailColumns = allColumns.length > coreColumnCount
  function setPage(page: number): void {
    if (page < 1 || page > breakdown.pagination.total_pages) return
    onPage(page)
  }

  function setPageSize(pageSize: number): void {
    if (pageSize === 20 || pageSize === 50 || pageSize === 100) onPageSize(pageSize)
  }

  const attemptTotal = breakdown.attempt_total
  const normalRate = formatPercent(
    attemptTotal.normal_attempt_count,
    attemptTotal.attempt_count,
    locale,
  )

  return (
    <VStack gap={2} data-usage-breakdown-shell="">
      {hasDetailColumns ? (
        <HStack align="center" justify="end">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            icon={<Icon icon={Columns3} size="sm" />}
            label={
              expandedColumns
                ? t('monitor.usage.breakdown.showCoreColumns', { count: coreColumnCount })
                : t('monitor.usage.breakdown.showAllColumns', { count: allColumns.length })
            }
            aria-pressed={expandedColumns}
            data-testid="usage-columns-toggle"
            onClick={() => setShowAllColumns((prev) => !prev)}
          />
        </HStack>
      ) : null}
      <UsageTable
        caption={t('monitor.usage.breakdown.caption')}
        rows={breakdown.rows}
        visibleColumns={visibleColumns}
        rowKey={rowKey}
        sort={sort}
        sortDirection={sortDirection}
        onSort={onSort}
      />
      <HStack
        align="center"
        justify="between"
        wrap="wrap"
        gap={3}
        data-usage-summary-strip=""
      >
        <Text as="span" type="supporting" weight="semibold">
          {t('monitor.usage.breakdown.totalSummary', {
            count: formatInteger(breakdown.rows.length, locale),
          })}
        </Text>
        <HStack align="center" gap={4} wrap="wrap" data-usage-summary-metrics="">
          <HStack align="center" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.usage.breakdown.columns.attempts')}
            </Text>
            <Text as="span" data-usage-sum-val="">
              {formatInteger(attemptTotal.attempt_count, locale)}
            </Text>
          </HStack>
          <HStack align="center" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.usage.breakdown.columns.normalShort')}
            </Text>
            <Text as="span" data-usage-sum-val="ok">
              {normalRate}
            </Text>
          </HStack>
          <HStack align="center" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.usage.breakdown.columns.slowShort')}
            </Text>
            <Text as="span" data-usage-sum-val={attemptTotal.slow_attempt_count > 0 ? 'slow' : ''}>
              {formatInteger(attemptTotal.slow_attempt_count, locale)}
            </Text>
          </HStack>
          <HStack align="center" gap={1}>
            <Text as="span" type="supporting" color="secondary">
              {t('monitor.usage.breakdown.columns.failureShort')}
            </Text>
            <Text as="span" data-usage-sum-val={attemptTotal.attempt_failure_count > 0 ? 'fail' : ''}>
              {formatInteger(attemptTotal.attempt_failure_count, locale)}
            </Text>
          </HStack>
        </HStack>
      </HStack>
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
    </VStack>
  )
}
