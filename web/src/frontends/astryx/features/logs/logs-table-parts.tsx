import { pixel, proportional, type TableColumn, type TablePlugin } from '@astryxdesign/core'

import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import {
  deriveLogRow,
  type LogRowContext,
  type LogRowDerived,
  type TranslateLog,
} from './logs-table-row-model'
import {
  ActionCell,
  CostCell,
  ModelProtocolCell,
  ResponseCell,
  RouteCell,
  TimeCell,
} from './logs-table-row'
import { TimingCell, TokensCell } from './logs-table-metrics-cells'

export type LogTableRow = {
  log: RequestLogItemDto
  newDay: boolean
  groupName: string | null
  groupDeleted: boolean
  derived: LogRowDerived
} & Record<string, unknown>

export function buildLogRows(
  logs: readonly RequestLogItemDto[],
  groupNames: Record<number, string>,
  groupsLoaded: boolean,
  locale: string,
  cacheRateFormatter: Intl.NumberFormat,
  translate: TranslateLog,
): LogTableRow[] {
  return logs.map((log, index) => {
    const previous = logs[index - 1]?.completed_at_ms
    const a = new Date(log.completed_at_ms)
    const b = previous === undefined ? null : new Date(previous)
    const newDay =
      index === 0 ||
      b === null ||
      a.getFullYear() !== b.getFullYear() ||
      a.getMonth() !== b.getMonth() ||
      a.getDate() !== b.getDate()
    const groupName = log.group_id === null ? null : (groupNames[log.group_id] ?? null)
    const groupDeleted = log.group_id !== null && groupsLoaded && groupName === null
    return {
      log,
      newDay,
      groupName,
      groupDeleted,
      derived: deriveLogRow(log, locale, cacheRateFormatter, translate),
    }
  })
}

export function buildLogTableAppearance(
  rowCount: number,
  headerAriaLabels: Record<string, string>,
  hoveredAffinityKey: string | null,
): TablePlugin<LogTableRow> {
  return {
    rowModel: 'flat',
    transformScrollWrapper: (scrollProps) => ({
      ...scrollProps,
      htmlProps: {
        ...scrollProps.htmlProps,
        'data-testid': 'logs-list',
      } as typeof scrollProps.htmlProps,
    }),
    transformTable: (tableProps) => ({
      ...tableProps,
      htmlProps: {
        ...tableProps.htmlProps,
        'aria-rowcount': rowCount + 1,
      } as typeof tableProps.htmlProps,
    }),
    transformHeaderRow: (rowProps) => ({
      ...rowProps,
      htmlProps: {
        ...rowProps.htmlProps,
        'aria-rowindex': 1,
      },
    }),
    transformHeaderCell: (cellProps, column) => {
      const label = headerAriaLabels[column.key]
      return {
        ...cellProps,
        htmlProps: {
          ...cellProps.htmlProps,
          ...(label ? { 'aria-label': label } : undefined),
        },
      }
    },
    transformBodyRow: (rowProps, item, index) => {
      const affMatch =
        hoveredAffinityKey !== null && item.log.affinity_key === hoveredAffinityKey
      return {
        ...rowProps,
        htmlProps: {
          ...rowProps.htmlProps,
          'data-testid': 'logs-list__record',
          'aria-rowindex': index + 2,
          ...(affMatch ? { 'data-aff-match': '' } : undefined),
        } as typeof rowProps.htmlProps,
      }
    },
    transformBodyCell: (cellProps, column) => {
      const testId = column.key === 'time' ? 'logs-list__time' : undefined
      return {
        ...cellProps,
        htmlProps: {
          ...cellProps.htmlProps,
          ...(testId ? { 'data-testid': testId } : undefined),
        } as typeof cellProps.htmlProps,
      }
    },
  }
}

export function buildLogTableColumns(
  isAccessKey: boolean,
  locale: string,
  ctx: LogRowContext,
  t: (key: MessageId, named?: Record<string, string | number>) => string,
): TableColumn<LogTableRow>[] {
  const cols: TableColumn<LogTableRow>[] = [
    {
      key: 'time',
      header: isAccessKey ? t('monitor.logs.columns.time') : t('monitor.logs.columns.timeAffinity'),
      width: pixel(isAccessKey ? 96 : 108),
      renderCell: (row) => <TimeCell log={row.log} newDay={row.newDay} ctx={ctx} />,
    },
  ]
  if (!isAccessKey) {
    cols.push({
      key: 'route',
      header: t('monitor.logs.columns.routeCredential'),
      width: proportional(1, { minWidth: 196 }),
      renderCell: (row) => (
        <RouteCell
          log={row.log}
          ctx={ctx}
          groupName={row.groupName}
          groupDeleted={row.groupDeleted}
        />
      ),
    })
  }
  cols.push(
    {
      key: 'modelProtocol',
      header: t('monitor.logs.columns.modelProtocol'),
      width: proportional(1.4, { minWidth: 268 }),
      renderCell: (row) => <ModelProtocolCell log={row.log} ctx={ctx} derived={row.derived} />,
    },
    {
      key: 'response',
      header: t('monitor.logs.columns.response'),
      width: pixel(162),
      renderCell: (row) => <ResponseCell log={row.log} derived={row.derived} />,
    },
    {
      key: 'cost',
      header: t('monitor.logs.columns.cost'),
      width: pixel(82),
      align: 'end',
      renderCell: (row) => <CostCell log={row.log} derived={row.derived} />,
    },
    {
      key: 'tokens',
      header: t('monitor.logs.columns.tokensCache'),
      width: pixel(124),
      align: 'end',
      renderCell: (row) => <TokensCell log={row.log} locale={locale} derived={row.derived} />,
    },
    {
      key: 'timing',
      header: t('monitor.logs.columns.timingCompact'),
      width: pixel(102),
      align: 'end',
      renderCell: (row) => <TimingCell log={row.log} ctx={ctx} derived={row.derived} />,
    },
    {
      key: 'actions',
      header: '',
      width: pixel(36),
      align: 'end',
      renderCell: (row) => <ActionCell log={row.log} ctx={ctx} />,
    },
  )
  return cols
}
