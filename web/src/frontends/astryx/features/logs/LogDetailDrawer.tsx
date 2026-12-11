import type { MessageId } from '@shared/i18n/message-ids'
import * as stylex from '@stylexjs/stylex'
import { Badge, Button, Skeleton } from '@astryxdesign/core'
import { useQuery } from '@tanstack/react-query'
import { ChevronRight, RefreshCw, TriangleAlert } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useIntl } from 'react-intl'

import type { ChannelDto } from '@shared/control/resources/channels'
import { revealCredential } from '@shared/control/resources/credentials'
import {
  requestLogDetailQueryOptions,
  type RequestLogAttemptDto,
} from '@shared/control/resources/request-logs'
import {
  formatCompactLogTokenCount,
  formatLogTokenCount,
  requestLogAttemptReasonSequences,
  requestLogAttemptReasonText,
  requestLogFirstScreen,
} from '@shared/domain/monitor/log-format'

import { useStableLoading } from '../../app/collection-loading'
import { useT } from '../../app/i18n'
import { useAppServices } from '../../app/services'
import { CopyButton } from '../../components/CopyButton'
import { DetailPanel } from '../../components/DetailPanel'
import { LogRouteIdentity } from './LogRouteIdentity'
import { PricingModeIndicator } from './PricingModeIndicator'
import { badgeIcons, badgeVariants, styles } from './log-detail-drawer.styles'
import {
  CredentialCopyChip,
  LogInstant,
  OverflowTip,
  logTranslator,
  statusTone,
} from './log-detail-drawer-parts'
import { AttemptChain } from './log-detail-attempts'
import { LogDetailSummary } from './log-detail-summary'
import { useLogDetailCost } from './log-detail-cost'
import { useLogDetailLabels } from './log-detail-labels'

export interface LogDetailDrawerProps {
  open: boolean
  requestId: string | undefined
  selfScoped?: boolean
  groupNames?: Record<number, string>
  groupsLoaded?: boolean
  providerUrls?: Record<number, string>
  channels?: Record<string, ChannelDto>
  onOpenChange: (open: boolean) => void
}

/** Classic LogDetailDrawer.vue — the ledger-style request log detail drawer. */
export function LogDetailDrawer({
  open,
  requestId,
  selfScoped = false,
  groupNames,
  groupsLoaded,
  providerUrls,
  channels,
  onOpenChange,
}: LogDetailDrawerProps) {
  const t = useT()
  const { locale } = useIntl()
  const { apiClient } = useAppServices()
  const detailQuery = useQuery(requestLogDetailQueryOptions(apiClient, requestId))
  const initialLoading = useStableLoading(open && detailQuery.isPending)
  const log = detailQuery.data

  const [errorMessageExpanded, setErrorMessageExpanded] = useState(true)
  const [expandedAttemptErrorMessages, setExpandedAttemptErrorMessages] = useState<Set<number>>(
    new Set(),
  )

  // Classic useAbortControllerPool: pending credential reveals die with the
  // drawer, the selected request, or a close.
  const copyControllersRef = useRef(new Set<AbortController>())
  const abortCopies = useCallback(() => {
    for (const controller of copyControllersRef.current) controller.abort()
    copyControllersRef.current.clear()
  }, [])
  useEffect(() => abortCopies, [abortCopies])
  useEffect(() => {
    abortCopies()
  }, [requestId, abortCopies])
  useEffect(() => {
    if (!open) abortCopies()
  }, [open, abortCopies])

  // Render-phase mirrors of the classic watchers — the React-sanctioned
  // "adjust state during render" replacement for watch() resets.
  const logRequestId = log?.request_id
  const [seenLogRequestId, setSeenLogRequestId] = useState(logRequestId)
  if (logRequestId !== seenLogRequestId) {
    setSeenLogRequestId(logRequestId)
    setExpandedAttemptErrorMessages(new Set(log?.attempts.map(({ sequence }) => sequence) ?? []))
  }

  const [seenRequestId, setSeenRequestId] = useState(requestId)
  if (requestId !== seenRequestId) {
    setSeenRequestId(requestId)
    setErrorMessageExpanded(true)
    setExpandedAttemptErrorMessages(new Set())
  }

  const [wasOpen, setWasOpen] = useState(open)
  if (open !== wasOpen) {
    setWasOpen(open)
    if (open) {
      setErrorMessageExpanded(true)
      setExpandedAttemptErrorMessages(new Set(log?.attempts.map(({ sequence }) => sequence) ?? []))
    }
  }

  let finalAttempt: RequestLogAttemptDto | null = null
  if (log !== undefined && log.attempts.length > 0) {
    const reversed = [...log.attempts].reverse()
    finalAttempt =
      reversed.find(
        (attempt) =>
          attempt.group_id === log.group_id &&
          attempt.channel_id === log.channel_id &&
          attempt.credential_id === log.credential_id,
      ) ?? reversed[0]
  }

  // 首屏结论（最终状态 / 尝试次数 / 关键原因）的取值顺序与去重都由 log-format 的
  // 纯函数固定，这里只把翻译函数传进去并暴露给模板。
  const firstScreen = log ? requestLogFirstScreen(log, logTranslator(t)) : null
  const keyReasonLabel = firstScreen?.key_reason_label ?? ''
  const keyReasonText = firstScreen?.key_reason_text ?? ''
  const keyReasonCode = firstScreen?.key_reason_code ?? ''
  const requestErrorCode = firstScreen?.request_error_code ?? ''

  const drawerDescription = t(
    selfScoped ? 'monitor.logs.drawer.descriptionSelfScoped' : 'monitor.logs.drawer.description',
  )
  const {
    operationLabel,
    upstreamProtocolLabel,
    reasoningLabel,
    upstreamReasoningLabel,
    dispatchStateLabel,
  } = useLogDetailLabels({ log, locale, t })
  const {
    channelDefinition,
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
  } = useLogDetailCost({ log, channels, locale, t })

  function isFinalAttempt(attempt: RequestLogAttemptDto): boolean {
    return finalAttempt?.sequence === attempt.sequence
  }

  function showAttemptOperation(attempt: RequestLogAttemptDto): boolean {
    const requestOperation = log?.operation ?? null
    return (
      attempt.operation !== null &&
      (requestOperation === null || attempt.operation !== requestOperation)
    )
  }

  function accessKeyLabel(): string {
    const key = log?.access_key
    if (!key) return '—'
    // 控制面观察（access_key_id = 0）没有访问密钥，不能读成“引用的密钥已删除”。
    if (key.id === 0) return '—'
    if (key.deleted) return t('monitor.logs.deletedRef', { id: key.id })
    return key.name ? `${key.name} · #${key.id}` : `#${key.id}`
  }

  function finalGroupName(): string | null {
    const groupID = log?.group_id
    if (groupID === null || groupID === undefined) return null
    return (
      [...(log?.attempts ?? [])].reverse().find(({ group_id }) => group_id === groupID)
        ?.group_name ??
      groupNames?.[groupID] ??
      null
    )
  }

  function groupDeleted(groupID: number | null): boolean {
    return groupID !== null && groupsLoaded === true && groupNames?.[groupID] === undefined
  }

  function groupResolved(groupID: number | null): boolean {
    return groupID !== null && groupsLoaded === true && groupNames?.[groupID] !== undefined
  }

  // 已知渠道的密钥展示为掩码，复制时通过受保护的 reveal 接口取真值。
  const revealsCredential = channelDefinition(log?.channel_id) !== null

  async function resolveCredentialCopyValue(): Promise<string> {
    const record = log
    if (!record || record.group_id === null || record.credential_id === null) return ''
    const controller = new AbortController()
    copyControllersRef.current.add(controller)
    try {
      const result = await revealCredential(
        apiClient,
        record.group_id,
        record.credential_id,
        controller.signal,
      )
      const values = Object.values(result.credential)
      return values.length === 1 ? values[0] : JSON.stringify(result.credential)
    } finally {
      copyControllersRef.current.delete(controller)
    }
  }

  function finalChannel(): ChannelDto | null {
    return channelDefinition(log?.channel_id)
  }

  // 请求级已汇总的原因不在尝试首屏重复，同样的摘要也只在最早一个尝试上展示。
  const visibleAttemptReasonSequences = log
    ? requestLogAttemptReasonSequences(log)
    : new Set<number>()

  function isAttemptReasonVisible(attempt: RequestLogAttemptDto): boolean {
    return visibleAttemptReasonSequences.has(attempt.sequence)
  }

  // attempt 首屏原因与请求级关键原因共享同一身份规则：摘要优先，摘要为空时降级为错误码。
  function attemptReasonText(attempt: RequestLogAttemptDto): string {
    return isAttemptReasonVisible(attempt) ? requestLogAttemptReasonText(attempt) : ''
  }

  function attemptReasonLabel(attempt: RequestLogAttemptDto): string {
    if (!isAttemptReasonVisible(attempt)) return ''
    return attempt.error_summary.trim() !== ''
      ? t('monitor.logs.drawer.errorSummary')
      : t('monitor.logs.drawer.errorCode')
  }

  // 首屏已用降级后的错误码表达该原因时，折叠详情不再重复同一个码。
  function attemptErrorCodeNeedsDetails(attempt: RequestLogAttemptDto): boolean {
    const code = attempt.error_code.trim()
    return code !== '' && code !== attemptReasonText(attempt).trim()
  }

  function toggleAttemptErrorMessage(sequence: number): void {
    setExpandedAttemptErrorMessages((current) => {
      const next = new Set(current)
      if (next.has(sequence)) next.delete(sequence)
      else next.add(sequence)
      return next
    })
  }

  return (
    // isOpen toggles rather than unmounting: Dialog's close path runs the
    // invoker focus restore only when the element transitions to closed.
    <DetailPanel
      isOpen={open}
      onOpenChange={onOpenChange}
      title={t('monitor.logs.drawer.title')}
      subtitle={drawerDescription}
      width="wide"
    >
      {(open && detailQuery.isPending) || initialLoading ? (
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
      ) : detailQuery.isError || log === undefined ? (
        <div role="alert" {...stylex.props(styles.queryFeedback, styles.queryFeedbackError)}>
          <TriangleAlert size={18} aria-hidden="true" />
          <span {...stylex.props(styles.queryFeedbackText)}>
            {t('monitor.logs.drawer.loadFailed')}
          </span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            xstyle={styles.queryFeedbackRetry}
            label={t('common.retry')}
            icon={<RefreshCw size={15} aria-hidden="true" />}
            onClick={() => void detailQuery.refetch()}
          />
        </div>
      ) : (
        <div data-testid="log-detail" {...stylex.props(styles.detail)}>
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
              accessKeyLabel,
              operationLabel,
              reasoningLabel,
            }}
          />
          {!selfScoped && (
            <section {...stylex.props(styles.section)} data-testid="log-detail__section">
              <h3 {...stylex.props(styles.sectionTitle)}>
                {t('monitor.logs.drawer.finalExecution')}
              </h3>
              <dl {...stylex.props(styles.grid)}>
                <div {...stylex.props(styles.gridCell, styles.wide)}>
                  <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.routeIdentity')}</dt>
                  <dd {...stylex.props(styles.description, styles.route)}>
                    <LogRouteIdentity
                      groupId={log.group_id}
                      groupName={finalGroupName()}
                      groupDeleted={groupDeleted(log.group_id)}
                      groupResolved={groupResolved(log.group_id)}
                      providerUrl={
                        log.group_id === null ? null : (providerUrls?.[log.group_id] ?? null)
                      }
                      channelId={log.channel_id}
                      channel={finalChannel()}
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
                <div {...stylex.props(styles.gridCell)}>
                  <dt {...stylex.props(styles.term)}>
                    {t('monitor.logs.drawer.upstreamProtocol')}
                  </dt>
                  <dd {...stylex.props(styles.description)}>
                    {upstreamProtocolLabel(log.upstream_protocol)}
                  </dd>
                </div>
                <div {...stylex.props(styles.gridCell)}>
                  <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.upstreamModel')}</dt>
                  <dd {...stylex.props(styles.description)}>
                    <code>{log.upstream_model ?? '—'}</code>
                    {upstreamReasoningLabel(
                      finalAttempt?.reasoning ?? null,
                      finalAttempt?.route_mode ?? null,
                    ) !== '' && (
                      <small {...stylex.props(styles.reasoning)}>
                        {upstreamReasoningLabel(
                          finalAttempt?.reasoning ?? null,
                          finalAttempt?.route_mode ?? null,
                        )}
                      </small>
                    )}
                  </dd>
                </div>
              </dl>
              {(log.model_consistency === 'unknown' || log.model_consistency === 'mismatch') && (
                <div
                  {...stylex.props(
                    styles.modelObservation,
                    log.model_consistency === 'mismatch' && styles.modelObservationMismatch,
                  )}
                >
                  <div {...stylex.props(styles.modelObservationHeading)}>
                    <strong>{t('monitor.logs.drawer.modelObservation')}</strong>
                    <Badge
                      variant={
                        badgeVariants[log.model_consistency === 'mismatch' ? 'warning' : 'neutral']
                      }
                      icon={(() => {
                        const ObservationIcon =
                          badgeIcons[log.model_consistency === 'mismatch' ? 'warning' : 'neutral']
                        return <ObservationIcon size={12} aria-hidden="true" />
                      })()}
                      label={t(
                        log.model_consistency === 'mismatch'
                          ? 'monitor.logs.modelConsistency.mismatchLabel'
                          : 'monitor.logs.modelConsistency.unknownLabel',
                      )}
                      xstyle={styles.badge}
                    />
                  </div>
                  <dl {...stylex.props(styles.grid)}>
                    <div {...stylex.props(styles.gridCell)}>
                      <dt {...stylex.props(styles.term)}>
                        {t('monitor.logs.drawer.requestedModel')}
                      </dt>
                      <dd {...stylex.props(styles.description)}>
                        <code>{log.upstream_model ?? '—'}</code>
                      </dd>
                    </div>
                    <div {...stylex.props(styles.gridCell)}>
                      <dt {...stylex.props(styles.term)}>
                        {t('monitor.logs.drawer.reportedModel')}
                      </dt>
                      <dd {...stylex.props(styles.description)}>
                        <code>
                          {log.upstream_reported_model ??
                            t('monitor.logs.modelConsistency.notObserved')}
                        </code>
                      </dd>
                    </div>
                  </dl>
                </div>
              )}
            </section>
          )}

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
                  <dt {...stylex.props(styles.term)}>
                    {t('monitor.logs.drawer.usage.usageStateLabel')}
                  </dt>
                  <dd {...stylex.props(styles.description)}>{usageStateLabel}</dd>
                </div>
                <div {...stylex.props(styles.gridCell)}>
                  <dt {...stylex.props(styles.term)}>
                    {t('monitor.logs.drawer.usage.costStateLabel')}
                  </dt>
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
                    <dt {...stylex.props(styles.term)}>
                      {t('monitor.logs.drawer.usage.estimatedCost')}
                    </dt>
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

          {!selfScoped && (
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
          )}
        </div>
      )}
    </DetailPanel>
  )
}
