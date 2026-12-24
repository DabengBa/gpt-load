import * as stylex from '@stylexjs/stylex'

import type { MessageId } from '@shared/i18n/message-ids'

import type { RequestLogAttemptDto } from '@shared/control/resources/request-logs'
import type { ChannelDto } from '@shared/control/resources/channels'
import { formatLogDuration } from '@shared/domain/monitor/log-format'

import { LogRouteIdentity } from './LogRouteIdentity'
import { Badge, Collapsible, VStack, Text } from '@astryxdesign/core'
import { TranslatedTerm } from './log-detail-attempts'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import { attemptTone, errorMessageNeedsDisclosure, timingTone } from './log-detail-drawer-model'
import { badgeIcons, badgeVariants, styles } from './log-detail-drawer.styles'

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
    <dl {...stylex.props(styles.grid, styles.attemptDetailsGrid)}>
      {!isFinalAttempt(attempt) && (
        <>
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.upstreamProtocol')}</dt>
            <dd {...stylex.props(styles.description)}>
              {upstreamProtocolLabel(attempt.upstream_protocol)}
            </dd>
          </div>
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.upstreamModel')}</dt>
            <dd {...stylex.props(styles.description)}>
              <code>{attempt.upstream_model ?? '—'}</code>
            </dd>
          </div>
        </>
      )}
      {showAttemptOperation(attempt) && (
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.operation')}</dt>
          <dd {...stylex.props(styles.description)}>{operationLabel(attempt.operation)}</dd>
        </div>
      )}
      <div {...stylex.props(styles.gridCell)}>
        <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.dispatchState')}</dt>
        <dd {...stylex.props(styles.description)}>{dispatchStateLabel(attempt)}</dd>
      </div>
      {stream && (
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.clientStreamState')}</dt>
          <dd {...stylex.props(styles.description)}>
            {attempt.committed
              ? t('monitor.logs.drawer.clientStreamStarted')
              : t('monitor.logs.drawer.clientStreamNotStarted')}
          </dd>
        </div>
      )}
      <div {...stylex.props(styles.gridCell)}>
        <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.attemptDuration')}</dt>
        <dd {...stylex.props(styles.description, timingTone(attempt.feedback_status))}>
          {formatLogDuration(attempt.duration_ms)}
        </dd>
      </div>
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
      <div {...stylex.props(styles.gridCell)}>
        <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.subsequentAttempt')}</dt>
        <dd {...stylex.props(styles.description)}>
          {attempt.will_retry
            ? t('monitor.logs.drawer.subsequentAttemptOccurred')
            : t('monitor.logs.drawer.noSubsequentAttempt')}
        </dd>
      </div>
    </dl>
  )
}

function AttemptDetails(props: AttemptItemProps) {
  const { t, attempt, errorCodeNeedsDetails } = props
  return (
    <Collapsible
      defaultIsOpen
      chevronPosition="start"
      trigger={
        <span {...stylex.props(styles.attemptDetailsSummary)}>
          {t('monitor.logs.drawer.attemptDetails')}
        </span>
      }
      xstyle={styles.attemptDetails}
    >
      <AttemptDetailFields {...props} />
      {errorCodeNeedsDetails(attempt) && (
        <div {...stylex.props(styles.errorMessage, styles.errorMessageAttempt)}>
          <Text as="p" display="block" xstyle={styles.errorMessageCode}>
            <span>{t('monitor.logs.drawer.errorCode')}</span>
            <code {...stylex.props(styles.errorMessageCodeValue)}>{attempt.error_code}</code>
          </Text>
        </div>
      )}
    </Collapsible>
  )
}

export function AttemptItem(props: AttemptItemProps) {
  const { t, attempt, index, reasonText: getReasonText, operationLabel } = props
  const tone = attemptTone(attempt)
  const AttemptIcon = badgeIcons[tone]
  const reasonText = getReasonText(attempt)
  return (
    <article
      key={attempt.sequence}
      data-testid="log-attempt"
      {...stylex.props(
        styles.attempt,
        index === 0 && styles.attemptFirst,
        index > 0 && styles.attemptBordered,
      )}
    >
      <VStack as="header" xstyle={styles.attemptHeader}>
        <span>{t('monitor.logs.drawer.attempt', { sequence: attempt.sequence })}</span>
        <Badge
          variant={badgeVariants[tone]}
          icon={<AttemptIcon size={12} aria-hidden="true" />}
          label={`${t(
            `monitor.logs.failureCategory.${attempt.failure_category}` as MessageId,
          )}${attempt.status_code ? ` · ${attempt.status_code}` : ''}`}
          xstyle={styles.badge}
        />
      </VStack>
      <div {...stylex.props(styles.attemptPrimary)}>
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
        <span {...stylex.props(styles.attemptAction)}>
          <span {...stylex.props(styles.attemptActionLabel)}>
            {t('monitor.logs.drawer.gatewayAction')}
          </span>
          {operationLabel(attempt.operation)}
        </span>
      </div>
      {reasonText !== '' && (
        <div {...stylex.props(styles.attemptReason)}>
          <Text as="p" display="block" xstyle={styles.errorMessageLabel}>
            {props.reasonLabel(attempt)}
          </Text>
          <Text
            as="p"
            display="block"
            xstyle={[
              styles.errorMessageContent,
              !props.expanded &&
                errorMessageNeedsDisclosure(reasonText) &&
                styles.errorMessageCollapsed,
              !props.expanded &&
                errorMessageNeedsDisclosure(reasonText) &&
                styles.errorMessageCollapsedAttempt,
            ]}
          >
            {reasonText}
          </Text>
          {errorMessageNeedsDisclosure(reasonText) && (
            <ErrorMessageToggle
              expanded={props.expanded}
              onClick={() => props.toggleErrorMessage(attempt.sequence)}
            />
          )}
        </div>
      )}
      <AttemptDetails {...props} />
    </article>
  )
}
