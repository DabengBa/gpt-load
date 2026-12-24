import { Table, pixel, proportional, type TableColumn } from '@astryxdesign/core'
import type { TablePlugin } from '@astryxdesign/core/Table'
import { useMemo } from 'react'
import { useIntl } from 'react-intl'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { styles } from './logs-table.styles'
import {
  ActionCell,
  AffinityKeyCell,
  CostCell,
  createCacheRateFormatter,
  ModelProtocolCell,
  ResponseCell,
  RouteCell,
  TimeCell,
  TimingCell,
  TokensCell,
} from './logs-table-row'
import { deriveLogRow, type LogRowContext, type LogRowDerived } from './logs-table-row-model'

export interface LogsTableProps {
  logs: readonly RequestLogItemDto[]
  isAccessKey: boolean
  groupNames: Record<number, string>
  groupProviderUrls: Record<number, string>
  /** Groups options query resolved — a name still missing means deleted. */
  groupsLoaded: boolean
  channelsByID: Record<string, ChannelDto>
  onFilterGroup: (groupId: number) => void
  onFilterCredential: (credentialId: number) => void
  onFilterClientModel: (clientModel: string) => void
  onFilterAffinityKey: (affinityKey: string | null) => void
  onOpenDetail: (requestId: string) => void
}

type LogTableRow = {
  log: RequestLogItemDto
  newDay: boolean
  groupName: string | null
  groupDeleted: boolean
  derived: LogRowDerived
} & Record<string, unknown>

export function LogsTable(props: LogsTableProps) {
  const t = useT()
  const intl = useIntl()
  const locale = intl.locale
  const {
    logs,
    isAccessKey,
    groupNames,
    groupProviderUrls,
    groupsLoaded,
    channelsByID,
    onFilterGroup,
    onFilterCredential,
    onFilterClientModel,
    onFilterAffinityKey,
    onOpenDetail,
  } = props

  const ctx = useMemo<LogRowContext>(
    () => ({
      groupNames,
      groupProviderUrls,
      groupsLoaded,
      channelsByID,
      onFilterGroup,
      onFilterCredential,
      onFilterClientModel,
      onFilterAffinityKey,
      onOpenDetail,
    }),
    [
      groupNames,
      groupProviderUrls,
      groupsLoaded,
      channelsByID,
      onFilterGroup,
      onFilterCredential,
      onFilterClientModel,
      onFilterAffinityKey,
      onOpenDetail,
    ],
  )

  const cacheRateFormatter = useMemo(() => createCacheRateFormatter(locale), [locale])

  const rows: LogTableRow[] = useMemo(() => {
    const translate = (key: string, named?: Record<string, string | number>) =>
      t(key as MessageId, named)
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
  }, [cacheRateFormatter, groupNames, groupsLoaded, locale, logs, t])

  const headerAriaLabels = useMemo<Record<string, string>>(
    () => ({
      time: t('monitor.logs.columns.timeNewestFirst'),
      tokens: t('monitor.logs.columns.tokensDetail'),
      timing: t('monitor.logs.columns.timingDetail'),
    }),
    [t],
  )

  const appearance = useMemo<TablePlugin<LogTableRow>>(
    () => ({
      rowModel: 'flat',
      transformScrollWrapper: (scrollProps) => ({
        ...scrollProps,
        htmlProps: {
          ...scrollProps.htmlProps,
          'data-testid': 'logs-list',
        } as typeof scrollProps.htmlProps,
        xstyle: [...scrollProps.xstyle, styles.scrollWrapper],
      }),
      transformTable: (tableProps) => ({
        ...tableProps,
        htmlProps: {
          ...tableProps.htmlProps,
          'data-app-table': '',
          'aria-rowcount': logs.length + 1,
        } as typeof tableProps.htmlProps,
        xstyle: [
          ...tableProps.xstyle,
          styles.tableSurface,
          isAccessKey ? styles.tableSurfaceScoped : styles.tableSurfaceAdmin,
        ],
      }),
      transformHeaderRow: (rowProps) => ({
        ...rowProps,
        htmlProps: {
          ...rowProps.htmlProps,
          'aria-rowindex': 1,
        },
        xstyle: [...rowProps.xstyle, styles.headerRow],
      }),
      transformHeaderCell: (cellProps, column) => {
        const label = headerAriaLabels[column.key]
        return {
          ...cellProps,
          htmlProps: {
            ...cellProps.htmlProps,
            ...(label ? { 'aria-label': label } : undefined),
          },
          xstyle: [...cellProps.xstyle, styles.headerCell],
        }
      },
      transformBodyRow: (rowProps, _item, index) => ({
        ...rowProps,
        htmlProps: {
          ...rowProps.htmlProps,
          'data-testid': 'logs-list__record',
          'aria-rowindex': index + 2,
        } as typeof rowProps.htmlProps,
        xstyle: [...rowProps.xstyle, styles.bodyRow],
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
          xstyle: [
            ...cellProps.xstyle,
            styles.bodyCell,
            column.key === 'actions' ? styles.bodyCellCardAction : undefined,
          ],
        }
      },
    }),
    [headerAriaLabels, isAccessKey, logs.length],
  )

  const columns: TableColumn<LogTableRow>[] = useMemo(() => {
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
  }, [ctx, isAccessKey, locale, t])

  return (
    <Table<LogTableRow>
      data={rows}
      columns={columns}
      density="compact"
      dividers="rows"
      aria-label={t('monitor.logs.caption')}
      plugins={{ appearance }}
    />
  )
}
