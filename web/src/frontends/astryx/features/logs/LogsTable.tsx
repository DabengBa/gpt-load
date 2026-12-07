import * as stylex from '@stylexjs/stylex'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogItemDto } from '@shared/control/resources/request-logs'

import { useT } from '../../app/i18n'
import { styles } from './logs-table.styles'
import { LogRow } from './logs-table-row'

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
  const { logs, isAccessKey, ...ctx } = props

  return (
    <div
      {...stylex.props(styles.list, isAccessKey ? styles.listScoped : styles.listAdmin)}
      role="table"
      data-app-table
      data-testid="logs-list"
      aria-label={t('monitor.logs.caption')}
      aria-rowcount={logs.length + 1}
    >
      <div {...stylex.props(styles.headRow)} role="row" aria-rowindex={1}>
        <span
          role="columnheader"
          aria-label={t('monitor.logs.columns.timeNewestFirst')}
          {...stylex.props(styles.headCell)}
        >
          {t('monitor.logs.columns.time')}
        </span>
        {!isAccessKey && (
          <span role="columnheader" {...stylex.props(styles.headCell)}>
            {t('monitor.logs.columns.affinityKey')}
          </span>
        )}
        {!isAccessKey && (
          <span role="columnheader" {...stylex.props(styles.headCell)}>
            {t('monitor.logs.columns.route')}
          </span>
        )}
        <span role="columnheader" {...stylex.props(styles.headCell)}>
          {t('monitor.logs.columns.modelProtocol')}
        </span>
        <span role="columnheader" {...stylex.props(styles.headCell)}>
          {t('monitor.logs.columns.response')}
        </span>
        <span role="columnheader" {...stylex.props(styles.headCell)}>
          {t('monitor.logs.columns.cost')}
        </span>
        <span
          role="columnheader"
          aria-label={t('monitor.logs.columns.tokensDetail')}
          {...stylex.props(styles.headCell)}
        >
          {t('monitor.logs.columns.tokens')}
        </span>
        <span
          role="columnheader"
          aria-label={t('monitor.logs.columns.timingDetail')}
          {...stylex.props(styles.headCell)}
        >
          {t('monitor.logs.columns.timing')}
        </span>
        <span role="columnheader" {...stylex.props(styles.headCell)}>
          {t('monitor.logs.columns.actions')}
        </span>
      </div>

      {logs.map((log, index) => {
        const previous = logs[index - 1]?.completed_at_ms
        const a = new Date(log.completed_at_ms)
        const b = previous === undefined ? null : new Date(previous)
        const newDay =
          index === 0 ||
          b === null ||
          a.getFullYear() !== b.getFullYear() ||
          a.getMonth() !== b.getMonth() ||
          a.getDate() !== b.getDate()
        return (
          <LogRow
            key={log.request_id}
            log={log}
            rowIndex={index + 2}
            newDay={newDay}
            isAccessKey={isAccessKey}
            ctx={ctx}
          />
        )
      })}
    </div>
  )
}
