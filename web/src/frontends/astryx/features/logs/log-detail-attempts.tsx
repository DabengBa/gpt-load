import { Collapsible, Divider, HStack, Text, VStack } from '@astryxdesign/core'
import type { ReactNode } from 'react'

import type { RequestLogAttemptDto } from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import type { ChannelDto } from '@shared/control/resources/channels'

import { AttemptItem } from './log-detail-attempt-item'

export function TranslatedTerm({ label, value }: { label: string; value: ReactNode }) {
  return (
    <VStack gap={0.5}>
      <Text as="span" type="label" color="secondary">
        {label}
      </Text>
      <Text as="span" type="supporting">
        {value}
      </Text>
    </VStack>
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
    <VStack as="section" gap={2} paddingBlock={2} data-testid="log-detail__section">
      <Divider />
      {attempts.length > 0 ? (
        <Collapsible
          defaultIsOpen
          chevronPosition="start"
          trigger={
            <HStack align="center" gap={1.5}>
              <Text as="span" type="supporting" weight="semibold">
                {t('monitor.logs.drawer.attempts')}
              </Text>
              <Text as="span" type="code" color="secondary">
                {attempts.length}
              </Text>
            </HStack>
          }
        >
          <VStack gap={1} paddingBlockStart={1}>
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
          </VStack>
        </Collapsible>
      ) : (
        <Text as="p" display="block" type="supporting" color="secondary">
          {t('monitor.logs.drawer.noAttempts')}
        </Text>
      )}
    </VStack>
  )
}
