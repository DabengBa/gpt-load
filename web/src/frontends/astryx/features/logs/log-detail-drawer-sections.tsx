import * as stylex from '@stylexjs/stylex'
import { Badge, Button, Skeleton } from '@astryxdesign/core'
import { ChevronRight, RefreshCw, TriangleAlert } from 'lucide-react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  RequestLogAttemptDto,
  RequestLogDetailDto,
} from '@shared/control/resources/request-logs'
import { formatCompactLogTokenCount, formatLogTokenCount } from '@shared/domain/monitor/log-format'
import type { MessageId } from '@shared/i18n/message-ids'

import { CopyButton } from '../../components/CopyButton'
import { AttemptChain } from './log-detail-attempts'
import { PricingModeIndicator } from './PricingModeIndicator'
import { LogRouteIdentity } from './LogRouteIdentity'
import { badgeIcons, badgeVariants, styles } from './log-detail-drawer.styles'
import { statusTone } from './log-detail-drawer-model'
import { CredentialCopyChip, LogInstant, OverflowTip } from './log-detail-drawer-parts'
import type { LogDetailCost } from './log-detail-cost'
import type { LogDetailLabels } from './log-detail-labels'
import { LogDetailSummary } from './log-detail-summary'

type T = (id: MessageId, values?: Record<string, string | number>) => string

export function DrawerSkeleton({ initialLoading, t }: { initialLoading: boolean; t: T }) {
  return (
    <section
      data-testid="skeleton-surface"
      data-variant="detail"
      {...stylex.props(styles.skeletonSurface, !initialLoading && styles.skeletonConcealed)}
      role={initialLoading ? 'status' : undefined}
      aria-label={initialLoading ? t('monitor.logs.drawer.loading') : undefined}
      aria-busy={initialLoading ? true : undefined}
      aria-hidden={initialLoading ? undefined : true}
    >
      <span {...stylex.props(styles.srOnly)}>{t('monitor.logs.drawer.loading')}</span>
      <Skeleton width="46%" height={32} radius={2} aria-hidden="true" />
      <Skeleton height={72} radius={2} aria-hidden="true" />
      <Skeleton height={50} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
      <Skeleton height={132} radius={2} aria-hidden="true" />
    </section>
  )
}

export function DrawerError({ t, onRetry }: { t: T; onRetry: () => void }) {
  return (
    <div role="alert" {...stylex.props(styles.queryFeedback, styles.queryFeedbackError)}>
      <TriangleAlert size={18} aria-hidden="true" />
      <span {...stylex.props(styles.queryFeedbackText)}>{t('monitor.logs.drawer.loadFailed')}</span>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        xstyle={styles.queryFeedbackRetry}
        label={t('common.retry')}
        icon={<RefreshCw size={15} aria-hidden="true" />}
        onClick={onRetry}
      />
    </div>
  )
}

export function DrawerHeader({ log, t }: { log: RequestLogDetailDto; t: T }) {
  return (
    <header {...stylex.props(styles.summary)}>
      <Badge
        variant={badgeVariants[statusTone(log.status)]}
        icon={(() => {
          const StatusIcon = badgeIcons[statusTone(log.status)]
          return <StatusIcon size={12} aria-hidden="true" />
        })()}
        label={`${t(`monitor.logs.status.${log.status}` as MessageId)}${
          log.status !== 'success' && log.status_code ? ` · ${log.status_code}` : ''
        }`}
        xstyle={styles.badge}
      />
      <span {...stylex.props(styles.time)}>
        <LogInstant instant={log.completed_at_ms} />
      </span>
      <span {...stylex.props(styles.requestId)}>
        <OverflowTip content={log.request_id} xstyle={styles.requestIdCode}>
          {log.request_id}
        </OverflowTip>
        <CopyButton
          value={log.request_id}
          label={t('monitor.logs.drawer.copyRequestId')}
          successLabel={t('common.copied')}
          failureLabel={t('common.copyFailed')}
          xstyle={styles.requestIdCopy}
        />
      </span>
    </header>
  )
}

export function DrawerSummary({
  log,
  selfScoped,
  keyReasonText,
  keyReasonLabel,
  keyReasonCode,
  requestErrorCode,
  errorMessageExpanded,
  setErrorMessageExpanded,
}: {
  log: RequestLogDetailDto
  selfScoped: boolean
  keyReasonText: string
  keyReasonLabel: string
  keyReasonCode: string
  requestErrorCode: string
  errorMessageExpanded: boolean
  setErrorMessageExpanded: (value: boolean | ((v: boolean) => boolean)) => void
}) {
  return (
    <LogDetailSummary
      {...{
        log,
        selfScoped,
        keyReasonText,
        keyReasonLabel,
        keyReasonCode,
        requestErrorCode,
        errorMessageExpanded,
        setErrorMessageExpanded,
      }}
    />
  )
}

export interface DrawerFinalProps {
  log: RequestLogDetailDto
  open: boolean
  requestId: string | undefined
  providerUrls: Record<number, string> | undefined
  t: T
  finalGroupName: string | null
  finalChannel: ChannelDto | null
  groupDeleted: (id: number | null) => boolean
  groupResolved: (id: number | null) => boolean
  revealsCredential: boolean
  resolveCredentialCopyValue: () => Promise<string>
  finalAttempt: RequestLogAttemptDto | null
  labels: LogDetailLabels
}
function DrawerFinalRoute({
  log,
  open,
  requestId,
  providerUrls,
  t,
  finalGroupName,
  finalChannel,
  groupDeleted,
  groupResolved,
  revealsCredential,
  resolveCredentialCopyValue,
}: {
  log: RequestLogDetailDto
  open: boolean
  requestId: string | undefined
  providerUrls: Record<number, string> | undefined
  t: T
  finalGroupName: string | null
  finalChannel: ChannelDto | null
  groupDeleted: (id: number | null) => boolean
  groupResolved: (id: number | null) => boolean
  revealsCredential: boolean
  resolveCredentialCopyValue: () => Promise<string>
}) {
  return (
    <div {...stylex.props(styles.gridCell, styles.wide)}>
      <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.routeIdentity')}</dt>
      <dd {...stylex.props(styles.description, styles.route)}>
        <LogRouteIdentity
          groupId={log.group_id}
          groupName={finalGroupName}
          groupDeleted={groupDeleted(log.group_id)}
          groupResolved={groupResolved(log.group_id)}
          providerUrl={log.group_id === null ? null : (providerUrls?.[log.group_id] ?? null)}
          channelId={log.channel_id}
          channel={finalChannel}
          credentialId={log.credential_id}
          credentialName={log.credential_name}
          credentialDeleted={log.credential_id !== null && log.credential_name === ''}
          appearance="plain"
        />
        {open && log.credential_name !== '' && (
          <CredentialCopyChip
            key={`${requestId}:${log.group_id}:${log.credential_id}`}
            value={log.credential_name}
            label={t('monitor.logs.drawer.copyCredential')}
            successLabel={t('common.copied')}
            failureLabel={t('common.copyFailed')}
            resolveValue={revealsCredential ? resolveCredentialCopyValue : undefined}
            xstyle={styles.routeCopyChip}
          />
        )}
      </dd>
    </div>
  )
}

function DrawerFinalModel({
  log,
  t,
  finalAttempt,
  upstreamProtocolLabel,
  upstreamReasoningLabel,
}: {
  log: RequestLogDetailDto
  t: T
  finalAttempt: RequestLogAttemptDto | null
  upstreamProtocolLabel: (value: RequestLogDetailDto['upstream_protocol']) => string
  upstreamReasoningLabel: LogDetailLabels['upstreamReasoningLabel']
}) {
  const reasoning = upstreamReasoningLabel(
    finalAttempt?.reasoning ?? null,
    finalAttempt?.route_mode ?? null,
  )
  return (
    <>
      <div {...stylex.props(styles.gridCell)}>
        <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.upstreamProtocol')}</dt>
        <dd {...stylex.props(styles.description)}>
          {upstreamProtocolLabel(log.upstream_protocol)}
        </dd>
      </div>
      <div {...stylex.props(styles.gridCell)}>
        <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.upstreamModel')}</dt>
        <dd {...stylex.props(styles.description)}>
          <code>{log.upstream_model ?? '—'}</code>
          {reasoning !== '' && <small {...stylex.props(styles.reasoning)}>{reasoning}</small>}
        </dd>
      </div>
    </>
  )
}

function DrawerFinalObservation({ log, t }: { log: RequestLogDetailDto; t: T }) {
  if (log.model_consistency !== 'unknown' && log.model_consistency !== 'mismatch') return null
  const mismatch = log.model_consistency === 'mismatch'
  const tone = mismatch ? 'warning' : 'neutral'
  return (
    <div {...stylex.props(styles.modelObservation, mismatch && styles.modelObservationMismatch)}>
      <div {...stylex.props(styles.modelObservationHeading)}>
        <strong>{t('monitor.logs.drawer.modelObservation')}</strong>
        <Badge
          variant={badgeVariants[tone]}
          icon={(() => {
            const ObservationIcon = badgeIcons[tone]
            return <ObservationIcon size={12} aria-hidden="true" />
          })()}
          label={t(
            mismatch
              ? 'monitor.logs.modelConsistency.mismatchLabel'
              : 'monitor.logs.modelConsistency.unknownLabel',
          )}
          xstyle={styles.badge}
        />
      </div>
      <dl {...stylex.props(styles.grid)}>
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.requestedModel')}</dt>
          <dd {...stylex.props(styles.description)}>
            <code>{log.upstream_model ?? '—'}</code>
          </dd>
        </div>
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.reportedModel')}</dt>
          <dd {...stylex.props(styles.description)}>
            <code>
              {log.upstream_reported_model ?? t('monitor.logs.modelConsistency.notObserved')}
            </code>
          </dd>
        </div>
      </dl>
    </div>
  )
}

export function DrawerFinal(props: DrawerFinalProps) {
  const {
    log,
    open,
    requestId,
    providerUrls,
    t,
    finalGroupName,
    finalChannel,
    groupDeleted,
    groupResolved,
    revealsCredential,
    resolveCredentialCopyValue,
    finalAttempt,
    labels,
  } = props
  const { upstreamProtocolLabel, upstreamReasoningLabel } = labels
  return (
    <section {...stylex.props(styles.section)} data-testid="log-detail__section">
      <h3 {...stylex.props(styles.sectionTitle)}>{t('monitor.logs.drawer.finalExecution')}</h3>
      <dl {...stylex.props(styles.grid)}>
        <DrawerFinalRoute
          log={log}
          open={open}
          requestId={requestId}
          providerUrls={providerUrls}
          t={t}
          finalGroupName={finalGroupName}
          finalChannel={finalChannel}
          groupDeleted={groupDeleted}
          groupResolved={groupResolved}
          revealsCredential={revealsCredential}
          resolveCredentialCopyValue={resolveCredentialCopyValue}
        />
        <DrawerFinalModel
          log={log}
          t={t}
          finalAttempt={finalAttempt}
          upstreamProtocolLabel={upstreamProtocolLabel}
          upstreamReasoningLabel={upstreamReasoningLabel}
        />
      </dl>
      <DrawerFinalObservation log={log} t={t} />
    </section>
  )
}

export interface DrawerUsageProps {
  log: RequestLogDetailDto
  selfScoped: boolean
  t: T
  locale: string
  cost: LogDetailCost
}
export function DrawerUsage({ log, selfScoped, t, locale, cost }: DrawerUsageProps) {
  const {
    usageDisplayState,
    costDisplayState,
    receipt,
    pricingIdentity,
    cacheRows,
    cacheRateLabel,
    formula,
    usageStateLabel,
    costStateLabel,
    costAmountLabel,
    receiptTotalLabel,
  } = cost
  return (
    <section {...stylex.props(styles.section)} data-testid="log-detail__section">
      <details
        data-testid="log-usage-chain"
        data-details-chevron-scope=""
        {...stylex.props(styles.attemptChain)}
      >
        <summary {...stylex.props(styles.chainSummary)}>
          <ChevronRight
            size={15}
            aria-hidden="true"
            data-details-chevron=""
            {...stylex.props(styles.chevron)}
          />
          <span>{t('monitor.logs.drawer.usage.title')}</span>
        </summary>
        <dl {...stylex.props(styles.grid, styles.usageChainGrid)}>
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.usage.usageStateLabel')}</dt>
            <dd {...stylex.props(styles.description)}>{usageStateLabel}</dd>
          </div>
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.usage.costStateLabel')}</dt>
            <dd {...stylex.props(styles.description)}>{costStateLabel}</dd>
          </div>
          {usageDisplayState === 'reported' && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.tokens.input')}</dt>
              <dd
                {...stylex.props(styles.description)}
                title={formatLogTokenCount(log.input_tokens, locale)}
              >
                {formatCompactLogTokenCount(log.input_tokens, locale)}
              </dd>
            </div>
          )}
          {usageDisplayState === 'reported' && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.tokens.output')}</dt>
              <dd
                {...stylex.props(styles.description)}
                title={formatLogTokenCount(log.output_tokens, locale)}
              >
                {formatCompactLogTokenCount(log.output_tokens, locale)}
              </dd>
            </div>
          )}
          {usageDisplayState === 'reported' && log.thinking_tokens !== undefined && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.tokens.thinking')}</dt>
              <dd
                {...stylex.props(styles.description)}
                title={
                  log.thinking_tokens === null
                    ? undefined
                    : formatLogTokenCount(log.thinking_tokens, locale)
                }
              >
                {log.thinking_tokens === null
                  ? '—'
                  : formatCompactLogTokenCount(log.thinking_tokens, locale)}
              </dd>
            </div>
          )}
          {cacheRows.map((row) => (
            <div key={row.label} {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{row.label}</dt>
              <dd {...stylex.props(styles.description)}>
                {formatLogTokenCount(row.value, locale)}
              </dd>
            </div>
          ))}
          {cacheRows.length > 0 && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.tokens.cacheHitRate')}</dt>
              <dd {...stylex.props(styles.description)}>{cacheRateLabel}</dd>
            </div>
          )}
          {costDisplayState !== 'unpriced' && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.usage.estimatedCost')}</dt>
              <dd {...stylex.props(styles.description, styles.cost)}>
                <span>{costAmountLabel}</span>
                <PricingModeIndicator
                  mode={log.pricing_mode}
                  contextThresholdTokens={log.context_threshold_tokens}
                  xstyle={[styles.pricingModeIndicator]}
                />
              </dd>
            </div>
          )}
          {!selfScoped && receipt !== undefined && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>{t('monitor.logs.receipt.identity')}</dt>
              <dd {...stylex.props(styles.description)}>
                <code>{pricingIdentity}</code>
              </dd>
            </div>
          )}

          {!selfScoped &&
            costDisplayState !== 'unpriced' &&
            receipt !== undefined &&
            usageDisplayState === 'reported' && (
              <div {...stylex.props(styles.gridCell, styles.wide)}>
                <dt {...stylex.props(styles.term)}>{t('monitor.logs.receipt.formula')}</dt>
                <dd {...stylex.props(styles.description, styles.formula)}>
                  <span>
                    {t('monitor.logs.receipt.input')} = {formula.input}
                  </span>
                  <span>
                    {t('monitor.logs.receipt.output')} = {formula.output}
                  </span>
                  <>
                    <span>
                      {t('monitor.logs.receipt.total')} = {receiptTotalLabel}
                    </span>
                    <small>{t('monitor.logs.receipt.rounding')}</small>
                  </>
                </dd>
              </div>
            )}
        </dl>
      </details>
    </section>
  )
}

export interface DrawerAttemptsProps {
  log: RequestLogDetailDto
  selfScoped: boolean
  t: T
  providerUrls: Record<number, string> | undefined
  groupNames: Record<number, string> | undefined
  groupsLoaded: boolean | undefined
  channelDefinition: (id: string | null | undefined) => ChannelDto | null
  attemptReasonText: (a: RequestLogAttemptDto) => string
  attemptReasonLabel: (a: RequestLogAttemptDto) => string
  attemptErrorCodeNeedsDetails: (a: RequestLogAttemptDto) => boolean
  expandedAttemptErrorMessages: Set<number>
  toggleAttemptErrorMessage: (sequence: number) => void
  labels: LogDetailLabels
  isFinalAttempt: (a: RequestLogAttemptDto) => boolean
  showAttemptOperation: (a: RequestLogAttemptDto) => boolean
}
export function DrawerAttempts(props: DrawerAttemptsProps) {
  const {
    log,
    selfScoped,
    t,
    providerUrls,
    groupNames,
    groupsLoaded,
    channelDefinition,
    attemptReasonText,
    attemptReasonLabel,
    attemptErrorCodeNeedsDetails,
    expandedAttemptErrorMessages,
    toggleAttemptErrorMessage,
    labels,
    isFinalAttempt,
    showAttemptOperation,
  } = props
  const { operationLabel, upstreamProtocolLabel, dispatchStateLabel } = labels
  const groupDeleted = (id: number | null): boolean =>
    id !== null && groupsLoaded === true && groupNames?.[id] === undefined
  const groupResolved = (id: number | null): boolean =>
    id !== null && groupsLoaded === true && groupNames?.[id] !== undefined
  return (
    <AttemptChain
      t={t}
      attempts={log.attempts}
      stream={log.stream}
      selfScoped={selfScoped}
      providerUrls={providerUrls}
      groupDeleted={groupDeleted}
      groupResolved={groupResolved}
      channelDefinition={channelDefinition}
      reasonText={attemptReasonText}
      reasonLabel={attemptReasonLabel}
      errorCodeNeedsDetails={attemptErrorCodeNeedsDetails}
      expandedErrorMessages={expandedAttemptErrorMessages}
      toggleErrorMessage={toggleAttemptErrorMessage}
      operationLabel={operationLabel}
      upstreamProtocolLabel={upstreamProtocolLabel}
      isFinalAttempt={isFinalAttempt}
      showAttemptOperation={showAttemptOperation}
      dispatchStateLabel={dispatchStateLabel}
    />
  )
}
