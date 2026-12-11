import * as stylex from '@stylexjs/stylex'
import type { ReactNode } from 'react'

import type { RequestLogAttemptDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import type { ChannelDto } from '@shared/control/resources/channels'

import { ChevronRight } from 'lucide-react'
import { styles } from './log-detail-drawer.styles'
import { AttemptItem } from './log-detail-attempt-item'

export function TranslatedTerm({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div {...stylex.props(styles.gridCell)}>
      <dt {...stylex.props(styles.term)}>{label}</dt>
      <dd {...stylex.props(styles.description)}>{value}</dd>
    </div>
  )
}

export interface AttemptChainProps {
  t: (id: MessageId, values?: Record<string, string | number>) => string
  attempts: readonly RequestLogAttemptDto[]
  stream: boolean
  selfScoped: boolean
  providerUrls: Record<number, string> | undefined
  groupDeleted: (groupID: number | null) => boolean
  groupResolved: (groupID: number | null) => boolean
  channelDefinition: (channelID: string | null | undefined) => ChannelDto | null
  reasonText: (attempt: RequestLogAttemptDto) => string
  reasonLabel: (attempt: RequestLogAttemptDto) => string
  errorCodeNeedsDetails: (attempt: RequestLogAttemptDto) => boolean
  expandedErrorMessages: Set<number>
  toggleErrorMessage: (sequence: number) => void
  operationLabel: (operation: RequestLogAttemptDto['operation']) => string
  upstreamProtocolLabel: (upstreamProtocol: RequestLogAttemptDto['upstream_protocol']) => string
  isFinalAttempt: (attempt: RequestLogAttemptDto) => boolean
  showAttemptOperation: (attempt: RequestLogAttemptDto) => boolean
  dispatchStateLabel: (attempt: RequestLogAttemptDto) => string
}

export function AttemptChain(props: AttemptChainProps) {
  const {
    t,
    attempts,
    stream,
    providerUrls,
    groupDeleted,
    groupResolved,
    channelDefinition,
    reasonText,
    reasonLabel,
    errorCodeNeedsDetails,
    expandedErrorMessages,
    toggleErrorMessage,
    operationLabel,
    upstreamProtocolLabel,
    isFinalAttempt,
    showAttemptOperation,
    dispatchStateLabel,
  } = props

  return (
    <section
      {...stylex.props(styles.section, styles.attemptSection)}
      data-testid="log-detail__section"
    >
      {attempts.length > 0 ? (
        <details open data-details-chevron-scope="" {...stylex.props(styles.attemptChain)}>
          <summary {...stylex.props(styles.chainSummary)}>
            <ChevronRight
              size={15}
              aria-hidden="true"
              data-details-chevron=""
              {...stylex.props(styles.chevron)}
            />
            <span>{t('monitor.logs.drawer.attempts')}</span>
            <span {...stylex.props(styles.chainCount)}>{attempts.length}</span>
          </summary>
          {attempts.map((attempt, index) => (
            <AttemptItem
              key={attempt.sequence}
              t={t}
              attempt={attempt}
              index={index}
              stream={stream}
              providerUrls={providerUrls}
              groupDeleted={groupDeleted}
              groupResolved={groupResolved}
              channelDefinition={channelDefinition}
              reasonText={reasonText}
              reasonLabel={reasonLabel}
              errorCodeNeedsDetails={errorCodeNeedsDetails}
              expanded={expandedErrorMessages.has(attempt.sequence)}
              toggleErrorMessage={toggleErrorMessage}
              operationLabel={operationLabel}
              upstreamProtocolLabel={upstreamProtocolLabel}
              isFinalAttempt={isFinalAttempt}
              showAttemptOperation={showAttemptOperation}
              dispatchStateLabel={dispatchStateLabel}
            />
          ))}
        </details>
      ) : (
        <p {...stylex.props(styles.empty)}>{t('monitor.logs.drawer.noAttempts')}</p>
      )}
    </section>
  )
}
