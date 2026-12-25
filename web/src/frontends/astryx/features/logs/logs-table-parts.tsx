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
  AffinityKeyCell,
  CostCell,
  ModelProtocolCell,
  ResponseCell,
  RouteCell,
  TimeCell,
  TimingCell,
  TokensCell,
} from './logs-table-row'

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
    transformBodyRow: (rowProps, _item, index) => ({
      ...rowProps,
      htmlProps: {
        ...rowProps.htmlProps,
        'data-testid': 'logs-list__record',
        'aria-rowindex': index + 2,
      } as typeof rowProps.htmlProps,
    }),
    transformBodyCell: (cellProps, column) => {
      const testId =
        column.key === 'time'
          ? 'logs-list__time'
          : column.key === 'affinityKey'
            ? 'logs-list__affinity-key-cell'
            : undefined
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
      header: t('monitor.logs.columns.time'),
      width: pixel(96),
      renderCell: (row) => <TimeCell log={row.log} newDay={row.newDay} />,
    },
  ]
  if (!isAccessKey) {
    cols.push(
      {
        key: 'affinityKey',
        header: t('monitor.logs.columns.affinityKey'),
        width: pixel(132),
        renderCell: (row) => <AffinityKeyCell log={row.log} ctx={ctx} />,
      },
      {
        key: 'route',
        header: t('monitor.logs.columns.route'),
        width: proportional(1),
        renderCell: (row) => (
          <RouteCell
            log={row.log}
            ctx={ctx}
            groupName={row.groupName}
            groupDeleted={row.groupDeleted}
          />
        ),
      },
    )
  }
  cols.push(
    {
      key: 'modelProtocol',
      header: t('monitor.logs.columns.modelProtocol'),
      width: proportional(1.15),
      renderCell: (row) => <ModelProtocolCell log={row.log} ctx={ctx} derived={row.derived} />,
    },
    {
      key: 'response',
      header: t('monitor.logs.columns.response'),
      width: pixel(120),
      renderCell: (row) => <ResponseCell log={row.log} derived={row.derived} />,
    },
    {
      key: 'cost',
      header: t('monitor.logs.columns.cost'),
      width: pixel(100),
      renderCell: (row) => <CostCell log={row.log} derived={row.derived} />,
    },
    {
      key: 'tokens',
      header: t('monitor.logs.columns.tokens'),
      width: pixel(128),
      renderCell: (row) => <TokensCell log={row.log} locale={locale} derived={row.derived} />,
    },
    {
      key: 'timing',
      header: t('monitor.logs.columns.timing'),
      width: pixel(124),
      renderCell: (row) => <TimingCell log={row.log} derived={row.derived} />,
    },
    {
      key: 'actions',
      header: t('monitor.logs.columns.actions'),
      width: pixel(58),
      renderCell: (row) => <ActionCell log={row.log} ctx={ctx} />,
    },
  )
  return cols
}
