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
    <table
      {...stylex.props(styles.list, isAccessKey ? styles.listScoped : styles.listAdmin)}
      data-app-table
      data-testid="logs-list"
      aria-label={t('monitor.logs.caption')}
      aria-rowcount={logs.length + 1}
    >
      <thead {...stylex.props(styles.rowGroup)}>
        <tr {...stylex.props(styles.headRow)} aria-rowindex={1}>
          <th
            aria-label={t('monitor.logs.columns.timeNewestFirst')}
            {...stylex.props(styles.headCell)}
          >
            {t('monitor.logs.columns.time')}
          </th>
          {!isAccessKey && (
            <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.affinityKey')}</th>
          )}
          {!isAccessKey && (
            <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.route')}</th>
          )}
          <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.modelProtocol')}</th>
          <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.response')}</th>
          <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.cost')}</th>
          <th
            aria-label={t('monitor.logs.columns.tokensDetail')}
            {...stylex.props(styles.headCell)}
          >
            {t('monitor.logs.columns.tokens')}
          </th>
          <th
            aria-label={t('monitor.logs.columns.timingDetail')}
            {...stylex.props(styles.headCell)}
          >
            {t('monitor.logs.columns.timing')}
          </th>
          <th {...stylex.props(styles.headCell)}>{t('monitor.logs.columns.actions')}</th>
        </tr>
      </thead>
      <tbody {...stylex.props(styles.rowGroup)}>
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
      </tbody>
    </table>
  )
}
