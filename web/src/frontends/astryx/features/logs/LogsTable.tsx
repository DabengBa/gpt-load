import { Table, VStack, useTableStickyColumns, type TableColumn } from '@astryxdesign/core'
import { useMemo, useState } from 'react'
import { useIntl } from 'react-intl'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { createCacheRateFormatter, type LogRowContext } from './logs-table-row-model'
import {
  buildLogRows,
  buildLogTableAppearance,
  buildLogTableColumns,
  type LogTableRow,
} from './logs-table-parts'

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

export function LogsTable(props: LogsTableProps) {
  const t = useT()
  const locale = useIntl().locale
  const [hoveredAffinityKey, setHoveredAffinityKey] = useState<string | null>(null)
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

  const maxDurationMs = useMemo(
    () =>
      Math.max(
        1,
        ...logs.map((log) => log.final_attempt_duration_ms ?? log.duration_ms ?? 0),
      ),
    [logs],
  )

  const ctx = useMemo<LogRowContext>(
    () => ({
      groupNames,
      groupProviderUrls,
      groupsLoaded,
      channelsByID,
      isAccessKey,
      maxDurationMs,
      onHoverAffinityKey: setHoveredAffinityKey,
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
      isAccessKey,
      maxDurationMs,
      onFilterGroup,
      onFilterCredential,
      onFilterClientModel,
      onFilterAffinityKey,
      onOpenDetail,
    ],
  )

  const cacheRateFormatter = useMemo(() => createCacheRateFormatter(locale), [locale])

  const rows: LogTableRow[] = useMemo(
    () =>
      buildLogRows(logs, groupNames, groupsLoaded, locale, cacheRateFormatter, (key, named) =>
        t(key as MessageId, named),
      ),
    [cacheRateFormatter, groupNames, groupsLoaded, locale, logs, t],
  )

  const headerAriaLabels = useMemo<Record<string, string>>(
    () => ({
      time: t('monitor.logs.columns.timeNewestFirst'),
      tokens: t('monitor.logs.columns.tokensDetail'),
      timing: t('monitor.logs.columns.timingDetail'),
    }),
    [t],
  )

  const appearance = useMemo(
    () => buildLogTableAppearance(logs.length, headerAriaLabels, hoveredAffinityKey),
    [headerAriaLabels, hoveredAffinityKey, logs.length],
  )

  const columns: TableColumn<LogTableRow>[] = useMemo(
    () => buildLogTableColumns(isAccessKey, locale, ctx, t),
    [ctx, isAccessKey, locale, t],
  )

  const stickyColumns = useTableStickyColumns<LogTableRow>({
    endKeys: ['actions'],
  })

  return (
    <VStack
      data-logs-table-shell=""
      data-aff-hover={hoveredAffinityKey !== null ? '' : undefined}
    >
      <Table<LogTableRow>
        data={rows}
        columns={columns}
        density="compact"
        dividers="rows"
        aria-label={t('monitor.logs.caption')}
        plugins={{ stickyColumns, appearance }}
      />
    </VStack>
  )
}
