import { Badge, Card, Code, Collapsible, Divider, Grid, HStack, Text, VStack } from '@astryxdesign/core'

import type { MessageId } from '@shared/i18n/message-ids'
import type { RequestLogAttemptDto } from '@shared/control/resources/request-logs'
import type { ChannelDto } from '@shared/control/resources/channels'
import { formatLogDuration } from '@shared/domain/monitor/log-format'

import { LogRouteIdentity } from './LogRouteIdentity'
import { TranslatedTerm } from './log-detail-attempts'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import {
  attemptTone,
  badgeIcons,
  badgeVariants,
  errorMessageNeedsDisclosure,
  timingColor,
} from './log-detail-drawer-model'

export interface AttemptItemProps {
  t: (id: MessageId, values?: Record<string, string | number>) => string
  attempt: RequestLogAttemptDto
  index: number
  stream: boolean
  providerUrls: Record<number, string> | undefined
  groupDeleted: (id: number | null) => boolean
  groupResolved: (id: number | null) => boolean
  channelDefinition: (id: string | null | undefined) => ChannelDto | null
  reasonText: (attempt: RequestLogAttemptDto) => string
  reasonLabel: (attempt: RequestLogAttemptDto) => string
  errorCodeNeedsDetails: (attempt: RequestLogAttemptDto) => boolean
  expanded: boolean
  toggleErrorMessage: (sequence: number) => void
  operationLabel: (operation: RequestLogAttemptDto['operation']) => string
  upstreamProtocolLabel: (protocol: RequestLogAttemptDto['upstream_protocol']) => string
  isFinalAttempt: (attempt: RequestLogAttemptDto) => boolean
  showAttemptOperation: (attempt: RequestLogAttemptDto) => boolean
  dispatchStateLabel: (attempt: RequestLogAttemptDto) => string
}

function AttemptDetailFields(props: AttemptItemProps) {
  const {
    t,
    attempt,
    stream,
    operationLabel,
    upstreamProtocolLabel,
    isFinalAttempt,
    showAttemptOperation,
    dispatchStateLabel,
  } = props
  return (
    <Grid columns={{ minWidth: 180, max: 2 }} gap={3}>
      {!isFinalAttempt(attempt) && (
        <>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.upstreamProtocol')}
            </Text>
            <Text as="span" type="supporting">
              {upstreamProtocolLabel(attempt.upstream_protocol)}
            </Text>
          </VStack>
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.upstreamModel')}
            </Text>
            <Code>{attempt.upstream_model ?? '—'}</Code>
          </VStack>
        </>
      )}
      {showAttemptOperation(attempt) && (
        <VStack gap={0.5}>
          <Text as="span" type="label" color="secondary">
            {t('monitor.logs.drawer.operation')}
          </Text>
          <Text as="span" type="supporting">
            {operationLabel(attempt.operation)}
          </Text>
        </VStack>
      )}
      <VStack gap={0.5}>
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.dispatchState')}
        </Text>
        <Text as="span" type="supporting">
          {dispatchStateLabel(attempt)}
        </Text>
      </VStack>
      {stream && (
        <VStack gap={0.5}>
          <Text as="span" type="label" color="secondary">
            {t('monitor.logs.drawer.clientStreamState')}
          </Text>
          <Text as="span" type="supporting">
            {attempt.committed
              ? t('monitor.logs.drawer.clientStreamStarted')
              : t('monitor.logs.drawer.clientStreamNotStarted')}
          </Text>
        </VStack>
      )}
      <VStack gap={0.5}>
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.attemptDuration')}
        </Text>
        <Text as="span" type="supporting" color={timingColor(attempt.feedback_status)}>
          {formatLogDuration(attempt.duration_ms)}
        </Text>
      </VStack>
      {attempt.failure_origin && (
        <TranslatedTerm
          label={t('monitor.logs.drawer.failureOrigin')}
          value={t(`monitor.logs.failureOrigin.${attempt.failure_origin}` as MessageId)}
        />
      )}
      {attempt.failure_scope && (
        <TranslatedTerm
          label={t('monitor.logs.drawer.failureScope')}
          value={t(`monitor.logs.failureScope.${attempt.failure_scope}` as MessageId)}
        />
      )}
      {attempt.retry_directive && (
        <TranslatedTerm
          label={t('monitor.logs.drawer.retryDirective')}
          value={t(`monitor.logs.retryDirective.${attempt.retry_directive}` as MessageId)}
        />
      )}
      {attempt.effect && (
        <TranslatedTerm
          label={t('monitor.logs.drawer.effect')}
          value={t(`monitor.logs.effect.${attempt.effect}` as MessageId)}
        />
      )}
      {attempt.rule_id && (
        <TranslatedTerm label={t('monitor.logs.drawer.ruleId')} value={attempt.rule_id} />
      )}
      <VStack gap={0.5}>
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.subsequentAttempt')}
        </Text>
        <Text as="span" type="supporting">
          {attempt.will_retry
            ? t('monitor.logs.drawer.subsequentAttemptOccurred')
            : t('monitor.logs.drawer.noSubsequentAttempt')}
        </Text>
      </VStack>
    </Grid>
  )
}

function AttemptDetails(props: AttemptItemProps) {
  const { t, attempt, errorCodeNeedsDetails } = props
  return (
    <Collapsible
      defaultIsOpen
      chevronPosition="start"
      trigger={
        <Text as="span" type="label" color="secondary">
          {t('monitor.logs.drawer.attemptDetails')}
        </Text>
      }
    >
      <VStack gap={2} paddingBlockStart={2}>
        <AttemptDetailFields {...props} />
        {errorCodeNeedsDetails(attempt) && (
          <HStack align="center" gap={2} wrap="wrap">
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.errorCode')}
            </Text>
            <Code>{attempt.error_code}</Code>
          </HStack>
        )}
      </VStack>
    </Collapsible>
  )
}

export function AttemptItem(props: AttemptItemProps) {
  const { t, attempt, index, reasonText: getReasonText, operationLabel } = props
  const tone = attemptTone(attempt)
  const AttemptIcon = badgeIcons[tone]
  const reasonText = getReasonText(attempt)
  return (
    <VStack as="article" key={attempt.sequence} data-testid="log-attempt" gap={2} paddingBlock={2}>
      {index > 0 && <Divider />}
      <HStack as="header" align="center" justify="between" gap={2}>
        <Text as="span" type="supporting" weight="semibold">
          {t('monitor.logs.drawer.attempt', { sequence: attempt.sequence })}
        </Text>
        <Badge
          variant={badgeVariants[tone]}
          icon={<AttemptIcon size={12} aria-hidden="true" />}
          label={`${t(
            `monitor.logs.failureCategory.${attempt.failure_category}` as MessageId,
          )}${attempt.status_code ? ` · ${attempt.status_code}` : ''}`}
        />
      </HStack>
      <VStack gap={1}>
        <LogRouteIdentity
          groupId={attempt.group_id}
          groupName={attempt.group_name}
          groupDeleted={props.groupDeleted(attempt.group_id)}
          groupResolved={props.groupResolved(attempt.group_id)}
          providerUrl={props.providerUrls?.[attempt.group_id] ?? null}
          channelId={attempt.channel_id}
          channel={props.channelDefinition(attempt.channel_id)}
          credentialId={attempt.credential_id}
          credentialName={attempt.credential_name}
          credentialDeleted={attempt.credential_id !== null && attempt.credential_name === ''}
          appearance="plain"
        />
        <HStack align="center" gap={1.5} wrap="wrap">
          <Text as="span" type="label" color="secondary">
            {t('monitor.logs.drawer.gatewayAction')}
          </Text>
          <Text as="span" type="label">
            {operationLabel(attempt.operation)}
          </Text>
        </HStack>
      </VStack>
      {reasonText !== '' && (
        <Card variant="muted" padding={3}>
          <VStack gap={1}>
            <Text as="p" display="block" type="label" color="secondary">
              {props.reasonLabel(attempt)}
            </Text>
            <Text
              as="p"
              display="block"
              type="supporting"
              maxLines={
                !props.expanded && errorMessageNeedsDisclosure(reasonText) ? 2 : undefined
              }
            >
              {reasonText}
            </Text>
            {errorMessageNeedsDisclosure(reasonText) && (
              <HStack>
                <ErrorMessageToggle
                  expanded={props.expanded}
                  onClick={() => props.toggleErrorMessage(attempt.sequence)}
                />
              </HStack>
            )}
          </VStack>
        </Card>
      )}
      <AttemptDetails {...props} />
    </VStack>
  )
}
