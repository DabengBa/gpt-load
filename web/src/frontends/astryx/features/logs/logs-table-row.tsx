import * as stylex from '@stylexjs/stylex'
import { Badge, Button, IconButton, Tooltip } from '@astryxdesign/core'
import {
  ArrowRight,
  Brain,
  CircleAlert,
  CircleCheck,
  CircleHelp,
  CircleOff,
  Info,
  Layers,
  Magnet,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react'
import { memo, type ReactNode } from 'react'
import { useIntl } from 'react-intl'

import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import {
  formatLogProviderTiming,
  formatLogOutputRate,
  formatLogReasoning,
  formatCompactLogTokenCount,
  formatLogTokenCount,
  hasRequestLogCache,
  reasoningBudgetSemantic,
  requestLogCostDisplayState,
  requestLogProtocolLabel,
  requestLogResponseTooltip,
  requestLogResponseTooltipVisible,
  requestLogUsageDisplayState,
} from '@shared/domain/monitor/log-format'
import { cacheHitRate } from '@shared/lib/cache-rate'
import {
  formatEstimatedCost,
  formatISOInstant,
  formatLocalInstantWithSeconds,
} from '@shared/lib/format'
import { currentTimeZone } from '@shared/lib/time'
import type { MessageId } from '@shared/i18n/message-ids'

import { useT } from '../../app/i18n'
import { styles as rowStyles } from './logs-table-row.styles'
import { LogProtocolConversion } from './LogProtocolConversion'
import { LogRouteIdentity } from './LogRouteIdentity'
import { PricingModeIndicator } from './PricingModeIndicator'
import type { LogsTableProps } from './LogsTable'

function formatLogDay(value: number): string {
  const date = new Date(value)
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

function formatLogTime(value: number): string {
  const date = new Date(value)
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

function CellLabel({ children }: { children: ReactNode }) {
  return <span {...stylex.props(rowStyles.cellLabel)}>{children}</span>
}

// Classic StatusBadge tones map onto DS Badge variants; classic compact badges
// always carry the tone icon.
const badgeVariants = {
  success: 'success',
  error: 'error',
  warning: 'warning',
  neutral: 'neutral',
} as const
const badgeIcons = {
  success: CircleCheck,
  error: CircleOff,
  warning: CircleAlert,
  neutral: CircleHelp,
} as const
type StatusTone = keyof typeof badgeVariants

function StatusBadge({ tone, label }: { tone: StatusTone; label: string }) {
  const ToneIcon: LucideIcon = badgeIcons[tone]
  return (
    <Badge variant={badgeVariants[tone]} icon={<ToneIcon size={12} aria-hidden />} label={label} />
  )
}

export type LogRowContext = Omit<LogsTableProps, 'logs' | 'isAccessKey'>

export const LogRow = memo(function LogRow({
  log,
  rowIndex,
  newDay,
  isAccessKey,
  ctx,
}: {
  log: RequestLogItemDto
  rowIndex: number
  newDay: boolean
  isAccessKey: boolean
  ctx: LogRowContext
}) {
  const t = useT()
  const intl = useIntl()
  const locale = intl.locale
  const translate = (key: string, named?: Record<string, string | number>) =>
    t(key as MessageId, named)

  const groupName = log.group_id === null ? null : (ctx.groupNames[log.group_id] ?? null)
  const groupDeleted = log.group_id !== null && ctx.groupsLoaded && groupName === null
  const channel = log.channel_id === null ? null : (ctx.channelsByID[log.channel_id] ?? null)

  const responseLabel = (() => {
    if (log.status === 'success') return t('monitor.logs.response.normal')
    if (log.status === 'error') {
      return log.stream && log.status_code === 200
        ? t('monitor.logs.response.streamError')
        : t('monitor.logs.response.errorWithCode', { code: log.status_code })
    }
    return t(`monitor.logs.status.${log.status}` as MessageId)
  })()

  // The meta line only carries information the badge does not already show.
  const responseMeta = (() => {
    const parts: string[] = []
    const badgeCarriesCode = log.status === 'error' && !(log.stream && log.status_code === 200)
    if (!badgeCarriesCode && (log.status === 'error' || log.status_code !== 200)) {
      parts.push(t('monitor.logs.response.httpStatus', { code: log.status_code }))
    }
    if (log.attempt_count > 1) {
      parts.push(t('monitor.logs.attemptCount', { count: log.attempt_count }))
    }
    if (log.error_code) parts.push(log.error_code)
    return parts.join(' · ')
  })()

  const modelConsistencyTooltip = t(
    log.model_consistency === 'mismatch'
      ? 'monitor.logs.modelConsistency.mismatchTooltip'
      : 'monitor.logs.modelConsistency.unknownTooltip',
    {
      upstream: log.upstream_model ?? '—',
      reported: log.upstream_reported_model ?? t('monitor.logs.modelConsistency.notObserved'),
    },
  )
  const modelConsistencyLabel = t(
    log.model_consistency === 'mismatch'
      ? 'monitor.logs.modelConsistency.mismatchLabel'
      : 'monitor.logs.modelConsistency.unknownLabel',
  )

  const showAffinityObservation =
    log.affinity_hit ||
    log.continuity_hit ||
    log.affinity_source !== 'none' ||
    log.affinity_state !== 'no_signal'

  // Bounded source/state pair only — raw prompt_cache_key, derived keys and
  // HMAC inputs never reach the UI (same rule as classic affinityTooltip).
  const affinityTooltip = [
    t('monitor.logs.affinitySourceLabel', {
      source: t(`monitor.logs.affinitySource.${log.affinity_source}` as MessageId),
    }),
    t('monitor.logs.affinityStateLabel', {
      state: t(`monitor.logs.affinityState.${log.affinity_state}` as MessageId),
    }),
    log.continuity_hit ? t('monitor.logs.continuityHit') : '',
    log.affinity_hit ? t('monitor.logs.drawer.affinity') : '',
  ]
    .filter(Boolean)
    .join('\n')

  const reasoningLabel = (() => {
    if (log.reasoning === null) return ''
    if (
      log.reasoning.mode === 'disabled' ||
      log.reasoning.effort === 'none' ||
      (log.reasoning.budget_tokens !== null &&
        reasoningBudgetSemantic(log.reasoning.budget_tokens) === 'disabled')
    ) {
      return t('monitor.logs.reasoning.compact', { value: 'disabled' })
    }
    return t('monitor.logs.reasoning.compact', {
      value: formatLogReasoning(log, locale),
    })
  })()

  // 列表行比例固定一位小数（classic cacheRateLabel）；抽屉与汇总仍用 shared
  // formatCacheHitRate 的零位裁剪格式。
  const cacheRateLabel = (): string => {
    const rate = cacheHitRate(log.cache_read_tokens, log.input_tokens)
    return rate === null
      ? '—'
      : new Intl.NumberFormat(locale, {
          style: 'percent',
          minimumFractionDigits: 1,
          maximumFractionDigits: 1,
        }).format(rate)
  }

  const cacheTooltip = () => {
    const details = (
      [
        ['monitor.logs.tokens.cacheRead', log.cache_read_tokens],
        ['monitor.logs.tokens.cacheWrite5m', log.cache_write_5m_tokens],
        ['monitor.logs.tokens.cacheWrite1h', log.cache_write_1h_tokens],
        ['monitor.logs.tokens.cacheWrite', log.cache_write_unknown_tokens],
      ] as const
    )
      .filter(([, value]) => value !== '0')
      .map(([key, value]) => `${t(key)} ${formatLogTokenCount(value, locale)}`)
    details.push(`${t('monitor.logs.tokens.cacheHitRate')} ${cacheRateLabel()}`)
    details.push(t('monitor.logs.tokens.cacheRecordedHint'))
    return details.join('\n')
  }

  const timingPrimary = formatLogProviderTiming(log)

  const costState = requestLogCostDisplayState(log)
  const costLabel =
    costState === 'complete' ? formatEstimatedCost(log.estimated_cost_nano_usd, locale) : '—'
  const usageState = requestLogUsageDisplayState(log)
  const cacheAvailable = log.usage_state === 'complete' || hasRequestLogCache(log)
  const partialUsage = log.usage_state === 'partial' ? t('monitor.logs.tokens.partial') : ''
  const cacheValue = cacheAvailable ? cacheRateLabel() : '—'
  const cacheLabel = cacheAvailable
    ? `${t('monitor.logs.tokens.cacheHitRate')} ${cacheValue}`
    : t('monitor.logs.tokens.cacheUnavailable')
  const thinkingLabel = t('monitor.logs.tokens.thinkingCompact', {
    count: log.thinking_tokens == null ? '—' : formatLogTokenCount(log.thinking_tokens, locale),
  })
  const outputRate = formatLogOutputRate(log, locale)
  const responseTip = requestLogResponseTooltip(log, translate)
  const responseTipVisible = requestLogResponseTooltipVisible(log)

  const statusTone: StatusTone =
    log.status === 'success'
      ? 'success'
      : log.status === 'error'
        ? 'error'
        : log.status === 'incomplete'
          ? 'warning'
          : 'neutral'

  return (
    <article
      {...stylex.props(rowStyles.record, rowIndex === 2 && rowStyles.recordFirst)}
      data-testid="logs-list__record"
      role="row"
      aria-rowindex={rowIndex}
    >
      <div
        role="cell"
        {...stylex.props(rowStyles.cell, rowStyles.time, rowStyles.mobileTime)}
        data-testid="logs-list__time"
      >
        <CellLabel>{t('monitor.logs.columns.time')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue)}>
          <small {...stylex.props(rowStyles.dayLabel, !newDay && rowStyles.repeatedDay)}>
            {formatLogDay(log.completed_at_ms)}
          </small>
          <time
            dateTime={formatISOInstant(log.completed_at_ms)}
            title={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
            aria-label={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
            tabIndex={0}
          >
            {formatLogTime(log.completed_at_ms)}
          </time>
        </span>
      </div>

      {!isAccessKey && (
        <div
          role="cell"
          {...stylex.props(rowStyles.cell, rowStyles.affinityKeyCell)}
          data-testid="logs-list__affinity-key-cell"
        >
          <CellLabel>{t('monitor.logs.columns.affinityKey')}</CellLabel>
          <span {...stylex.props(rowStyles.cellValue)}>
            {log.affinity_key !== null ? (
              <Tooltip content={log.affinity_key}>
                <Button
                  label={t('monitor.logs.filterAffinityKey', {
                    value: log.affinity_key,
                  })}
                  variant="ghost"
                  size="sm"
                  width="100%"
                  data-testid="logs-affinity-key-filter"
                  xstyle={rowStyles.affinityKey}
                  className={stylex.props(rowStyles.affinityKeyButton).className}
                  onClick={() => ctx.onFilterAffinityKey(log.affinity_key)}
                >
                  …{log.affinity_key.slice(-6)}
                </Button>
              </Tooltip>
            ) : (
              <code {...stylex.props(rowStyles.affinityKey)}>—</code>
            )}
          </span>
        </div>
      )}

      {!isAccessKey && (
        <div role="cell" {...stylex.props(rowStyles.cell)}>
          <CellLabel>{t('monitor.logs.columns.route')}</CellLabel>
          <span {...stylex.props(rowStyles.cellValue)}>
            <LogRouteIdentity
              groupId={log.group_id}
              groupName={groupName}
              providerUrl={
                log.group_id === null ? null : (ctx.groupProviderUrls[log.group_id] ?? null)
              }
              channelId={log.channel_id}
              channel={channel}
              credentialId={log.credential_id}
              credentialName={log.credential_name}
              groupDeleted={groupDeleted}
              groupResolved={ctx.groupsLoaded}
              credentialDeleted={log.credential_id !== null && log.credential_name === ''}
              filterable
              onFilterGroup={ctx.onFilterGroup}
              onFilterCredential={ctx.onFilterCredential}
            />
          </span>
        </div>
      )}

      <div role="cell" {...stylex.props(rowStyles.cell)}>
        <CellLabel>{t('monitor.logs.columns.modelProtocol')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue, rowStyles.inline)}>
          {log.client_model ? (
            <Tooltip content={log.client_model}>
              <Button
                label={t('monitor.logs.filterModel', { name: log.client_model })}
                variant="ghost"
                size="sm"
                data-testid="logs-list__model"
                xstyle={rowStyles.model}
                className={stylex.props(rowStyles.modelButton).className}
                onClick={() =>
                  log.client_model !== null && ctx.onFilterClientModel(log.client_model)
                }
              >
                {log.client_model}
              </Button>
            </Tooltip>
          ) : (
            <code {...stylex.props(rowStyles.model)} data-testid="logs-list__model">
              —
            </code>
          )}
          {log.upstream_model !== null && log.upstream_model !== log.client_model && (
            <Tooltip content={log.upstream_model}>
              <span
                {...stylex.props(rowStyles.modelMapping)}
                data-testid="logs-list__model-mapping"
              >
                -&gt;{log.upstream_model}
              </span>
            </Tooltip>
          )}
          {(log.model_consistency === 'unknown' || log.model_consistency === 'mismatch') && (
            <Tooltip content={modelConsistencyTooltip} touchTrigger="tap">
              <IconButton
                label={modelConsistencyLabel}
                variant="ghost"
                size="sm"
                icon={
                  log.model_consistency === 'mismatch' ? (
                    <TriangleAlert size={14} aria-hidden />
                  ) : (
                    <CircleHelp size={13} aria-hidden />
                  )
                }
                xstyle={[
                  rowStyles.hint,
                  log.model_consistency === 'mismatch' && rowStyles.hintMismatch,
                ]}
              />
            </Tooltip>
          )}
        </span>
        <span {...stylex.props(rowStyles.protocolLine)}>
          <Tooltip content={log.protocol}>
            <span
              {...stylex.props(rowStyles.protocol)}
              data-testid="logs-list__protocol"
              tabIndex={0}
            >
              {requestLogProtocolLabel(log.protocol)}
            </span>
          </Tooltip>
          {reasoningLabel !== '' && (
            <Tooltip content={reasoningLabel}>
              <small {...stylex.props(rowStyles.reasoning)}>{reasoningLabel}</small>
            </Tooltip>
          )}
          <LogProtocolConversion
            mode={log.route_mode}
            clientProtocol={log.protocol}
            upstreamProtocol={log.upstream_protocol}
          />
        </span>
      </div>

      <div role="cell" {...stylex.props(rowStyles.cell)}>
        <CellLabel>{t('monitor.logs.columns.response')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue)}>
          <span {...stylex.props(rowStyles.responsePrimary)}>
            {responseTipVisible ? (
              <Tooltip content={responseTip}>
                <span>
                  <StatusBadge tone={statusTone} label={responseLabel} />
                </span>
              </Tooltip>
            ) : (
              <StatusBadge tone={statusTone} label={responseLabel} />
            )}
            {showAffinityObservation && (
              <Tooltip content={affinityTooltip}>
                <span
                  {...stylex.props(rowStyles.hint, rowStyles.hintCompact)}
                  tabIndex={0}
                  aria-label={affinityTooltip}
                >
                  {log.affinity_hit ? (
                    <Magnet size={13} aria-hidden />
                  ) : log.continuity_hit ? (
                    <ArrowRight size={13} aria-hidden />
                  ) : (
                    <Info size={13} aria-hidden />
                  )}
                </span>
              </Tooltip>
            )}
          </span>
          {responseMeta !== '' && (
            <Tooltip content={responseTip}>
              <small
                {...stylex.props(rowStyles.responseMeta)}
                data-testid="logs-list__response-meta"
              >
                {responseMeta}
              </small>
            </Tooltip>
          )}
        </span>
      </div>

      <div role="cell" {...stylex.props(rowStyles.cell)}>
        <CellLabel>{t('monitor.logs.columns.cost')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue, rowStyles.costLine)}>
          <Tooltip content={costLabel}>
            <span
              data-tone={costState !== 'complete' ? 'warning' : undefined}
              {...stylex.props(
                rowStyles.ellipsis,
                costState !== 'complete' && rowStyles.stateWarning,
              )}
            >
              {costLabel}
            </span>
          </Tooltip>
          <PricingModeIndicator
            mode={log.pricing_mode}
            contextThresholdTokens={log.context_threshold_tokens}
            xstyle={[rowStyles.hint, rowStyles.hintCompact]}
          />
        </span>
      </div>

      <div role="cell" {...stylex.props(rowStyles.cell)}>
        <CellLabel>{t('monitor.logs.columns.tokens')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue)}>
          {usageState === 'reported' ? (
            <span {...stylex.props(rowStyles.tokenValues)} data-testid="logs-list__token-values">
              <Tooltip
                content={`${t('monitor.logs.tokens.input')}: ${formatLogTokenCount(log.input_tokens, locale)}\n${t('monitor.logs.tokens.output')}: ${formatLogTokenCount(log.output_tokens, locale)}`}
              >
                <span {...stylex.props(rowStyles.tokenLine, rowStyles.ellipsis)}>
                  {formatCompactLogTokenCount(log.input_tokens, locale)}
                  <span {...stylex.props(rowStyles.tokenSeparator)} aria-hidden>
                    /
                  </span>
                  {formatCompactLogTokenCount(log.output_tokens, locale)}
                </span>
              </Tooltip>
              <span {...stylex.props(rowStyles.tokenHints)}>
                {log.thinking_tokens !== undefined && (
                  <small
                    {...stylex.props(rowStyles.cacheState, rowStyles.tokenMetric)}
                    data-testid="log-thinking-tokens"
                    role="img"
                    aria-label={thinkingLabel}
                    title={thinkingLabel}
                  >
                    <Brain size={12} aria-hidden />
                    {log.thinking_tokens === null
                      ? '—'
                      : formatCompactLogTokenCount(log.thinking_tokens, locale)}
                  </small>
                )}
                <Tooltip
                  content={[partialUsage, cacheAvailable ? cacheTooltip() : cacheLabel]
                    .filter(Boolean)
                    .join('\n')}
                  touchTrigger="tap"
                >
                  <Button
                    label={[
                      cacheLabel,
                      cacheAvailable && t('monitor.logs.tokens.cacheDetails'),
                      partialUsage,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                    variant="ghost"
                    size="sm"
                    icon={<Layers size={12} aria-hidden />}
                    data-testid={
                      cacheAvailable ? 'logs-list__cache-rate' : 'logs-list__cache-state'
                    }
                    xstyle={[
                      rowStyles.hint,
                      rowStyles.cacheRate,
                      partialUsage ? rowStyles.hintMismatch : undefined,
                    ]}
                  >
                    {cacheValue}
                  </Button>
                </Tooltip>
              </span>
            </span>
          ) : (
            <>
              <span
                {...stylex.props(rowStyles.stateWarning)}
                data-testid="logs-list__state"
                data-tone="warning"
              >
                —
              </span>
              <small {...stylex.props(rowStyles.cacheState)} data-testid="logs-list__cache-state">
                {t(
                  log.usage_state === 'not_applicable'
                    ? 'monitor.logs.filters.usageState.not_applicable'
                    : 'monitor.logs.tokens.cacheUnavailable',
                )}
              </small>
            </>
          )}
        </span>
      </div>

      <div role="cell" {...stylex.props(rowStyles.cell)}>
        <CellLabel>{t('monitor.logs.columns.timing')}</CellLabel>
        <span {...stylex.props(rowStyles.cellValue)}>
          <Tooltip content={timingPrimary}>
            <span
              data-testid="logs-list__timing"
              data-tone={
                log.feedback_status === 'slow' || log.feedback_status === 'faulty'
                  ? log.feedback_status
                  : undefined
              }
              {...stylex.props(
                rowStyles.ellipsis,
                log.feedback_status === 'slow'
                  ? rowStyles.timingSlow
                  : log.feedback_status === 'faulty'
                    ? rowStyles.timingFaulty
                    : null,
              )}
            >
              {timingPrimary}
            </span>
          </Tooltip>
          {outputRate !== '—' && (
            <Tooltip content={outputRate}>
              <small {...stylex.props(rowStyles.timingMeta)}>{outputRate}</small>
            </Tooltip>
          )}
        </span>
      </div>

      <div role="cell" {...stylex.props(rowStyles.cell, rowStyles.action)}>
        <span {...stylex.props(rowStyles.actionLabel)}>{t('monitor.logs.columns.actions')}</span>
        <span {...stylex.props(rowStyles.cellValue, rowStyles.actionValue)}>
          <IconButton
            id={`log-details-${log.request_id}`}
            variant="ghost"
            size="sm"
            label={t('monitor.logs.details')}
            icon={<ArrowRight size={16} aria-hidden />}
            onClick={() => ctx.onOpenDetail(log.request_id)}
          />
        </span>
      </div>
    </article>
  )
})
