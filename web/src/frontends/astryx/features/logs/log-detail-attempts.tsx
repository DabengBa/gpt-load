import { Collapsible, Text } from '@astryxdesign/core'
import * as stylex from '@stylexjs/stylex'
import type { ReactNode } from 'react'

import type { RequestLogAttemptDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import type { ChannelDto } from '@shared/control/resources/channels'

import { styles } from './log-detail-drawer.styles'
import { AttemptItem } from './log-detail-attempt-item'

export function TranslatedTerm({ label, value }: { label: string; value: ReactNode }) {
  return (
    <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
      <dt {...stylex.props(styles.term)}>{label}</dt>
      <dd {...stylex.props(styles.description)}>{value}</dd>
    </Text>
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
        <Collapsible
          defaultIsOpen
          chevronPosition="start"
          trigger={
            <Text as="span" type="inherit" xstyle={styles.chainSummary}>
              <Text as="span" type="inherit">{t('monitor.logs.drawer.attempts')}</Text>
              <Text as="span" type="inherit" xstyle={styles.chainCount}>{attempts.length}</Text>
            </Text>
          }
          xstyle={styles.attemptChain}
        >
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
        </Collapsible>
      ) : (
        <Text as="p" display="block" xstyle={styles.empty}>
          {t('monitor.logs.drawer.noAttempts')}
        </Text>
      )}
    </section>
  )
}
