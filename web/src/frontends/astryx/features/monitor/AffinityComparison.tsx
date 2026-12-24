import { Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import { useIntl } from 'react-intl'
import type { UsageReportDto, UsageBreakdownSortDirection } from '@shared/control/resources/usage'
import type { GroupOptionDto } from '@shared/control/types'
import { useT } from '../../app/i18n'
import { UsageTable, type UsageColumn } from './UsageTable'

const styles = stylex.create({
  scope: { marginBlock: 10, color: 'var(--color-text-secondary)', fontSize: 'var(--text-meta)' },
})

type Row = UsageReportDto['affinity_comparison'][number]
function rowKey(row: Row) {
  return JSON.stringify([
    row.client_model,
    row.channel_id,
    row.upstream_model,
    row.protocol,
    row.operation,
    row.stream,
  ])
}
export function AffinityComparison({
  report,
  groupId,
  groups,
  direction,
  onDirection,
}: {
  report: UsageReportDto
  groupId: number | undefined
  groups: GroupOptionDto[]
  direction: UsageBreakdownSortDirection | undefined
  onDirection: (direction: UsageBreakdownSortDirection) => void
}) {
  const t = useT()
  const intl = useIntl()
  if (!report.affinity_detail_retained)
    return (
      <Text as="p" display="block">
        {t('monitor.usage.affinity.notRetained')}
      </Text>
    )
  if (!report.affinity_comparison.length)
    return (
      <Text as="p" display="block">
        {t('monitor.usage.affinity.empty')}
      </Text>
    )
  const admin = report.breakdown.scope === 'admin'
  const scope =
    groupId === undefined
      ? t('monitor.usage.filters.anyGroup')
      : (groups.find((g) => g.id === groupId)?.name ??
        t('monitor.usage.filters.deletedOrUnknown', { id: groupId }))
  const rows = direction
    ? [...report.affinity_comparison].sort((a, b) => {
        const order =
          a.client_model === b.client_model ? 0 : a.client_model < b.client_model ? -1 : 1
        return direction === 'asc' ? order : -order
      })
    : report.affinity_comparison
  const percent = (bp: number | null) =>
    bp === null
      ? '—'
      : intl.formatNumber(bp / 10000, { style: 'percent', maximumFractionDigits: 2 })
  const seconds = (ms: number | null) =>
    ms === null
      ? '—'
      : intl.formatNumber(ms / 1000, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + ' s'
  const columns: UsageColumn<Row>[] = [
    {
      key: 'client_model',
      labelId: 'monitor.usage.breakdown.columns.clientModel',
      sortKey: 'client_model',
      identity: true,
      numeric: false,
      cell: (r) => r.client_model || t('monitor.usage.breakdown.unknownModel'),
    },
    {
      key: 'model',
      labelId: 'monitor.usage.breakdown.columns.model',
      identity: true,
      cell: (r) => r.upstream_model || '—',
    },
    {
      key: 'channel',
      labelId: 'monitor.usage.breakdown.columns.channel',
      numeric: false,
      cell: (r) => r.channel_id || '—',
    },
    {
      key: 'hit',
      labelId: 'monitor.usage.affinity.hit',
      cell: (r) => intl.formatNumber(r.hit_count),
    },
    {
      key: 'miss',
      labelId: 'monitor.usage.affinity.miss',
      cell: (r) => intl.formatNumber(r.miss_count),
    },
    {
      key: 'fallback',
      labelId: 'monitor.usage.affinity.fallback',
      cell: (r) => intl.formatNumber(r.fallback_count),
    },
    {
      key: 'reuse',
      labelId: 'monitor.usage.affinity.routingReuseRate',
      cell: (r) => percent(r.routing_reuse_rate_basis_points),
    },
    {
      key: 'hitRead',
      labelId: 'monitor.usage.affinity.hitRead',
      cell: (r) => percent(r.hit.cache_read_share_basis_points),
    },
    {
      key: 'missRead',
      labelId: 'monitor.usage.affinity.missRead',
      cell: (r) => percent(r.miss.cache_read_share_basis_points),
    },
    {
      key: 'delta',
      labelId: 'monitor.usage.affinity.cacheReadDelta',
      title: t('monitor.usage.affinity.deltaHint'),
      primary: true,
      cell: (r) =>
        r.cache_read_delta_basis_points === null
          ? '—'
          : intl.formatNumber(r.cache_read_delta_basis_points / 100, {
              signDisplay: 'exceptZero',
              maximumFractionDigits: 2,
            }) + ' pp',
    },
    {
      key: 'request',
      labelId: 'monitor.usage.affinity.requestP50',
      cell: (r) => seconds(r.hit.request_first_response_p50_ms),
    },
    {
      key: 'attempt',
      labelId: 'monitor.usage.affinity.attemptP50',
      cell: (r) => seconds(r.hit.final_attempt_first_response_p50_ms),
    },
    {
      key: 'mode',
      labelId: 'monitor.usage.affinity.mode',
      numeric: false,
      cell: (r) =>
        [
          r.protocol,
          r.operation,
          r.stream ? t('monitor.usage.affinity.stream') : t('monitor.usage.affinity.nonStream'),
        ].join(' / '),
    },
  ]
  return (
    <>
      {admin && (
        <Text as="p" display="block" xstyle={styles.scope}>
          {t('monitor.usage.affinity.groupScope', { group: scope })}
        </Text>
      )}
      <UsageTable
        caption={t('monitor.usage.affinityTitle')}
        rows={rows}
        visibleColumns={admin ? columns : columns.filter((c) => c.key !== 'channel')}
        rowKey={rowKey}
        sort={direction ? 'client_model' : undefined}
        sortDirection={direction}
        onSort={(_, next) => onDirection(next)}
      />
    </>
  )
}
