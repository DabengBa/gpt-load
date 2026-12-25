import type { ChannelDto } from '@shared/control/resources/channels'
import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import {
  formatLogOutputRate,
  formatLogProviderTiming,
  formatLogReasoning,
  formatLogTokenCount,
  hasRequestLogCache,
  reasoningBudgetSemantic,
  requestLogCostDisplayState,
  requestLogResponseTooltip,
  requestLogResponseTooltipVisible,
  requestLogUsageDisplayState,
} from '@shared/domain/monitor/log-format'
import { cacheHitRate } from '@shared/lib/cache-rate'
import { formatEstimatedCost } from '@shared/lib/format'

export type TranslateLog = (key: string, named?: Record<string, string | number>) => string

export interface LogRowContext {
  groupNames: Record<number, string>
  groupProviderUrls: Record<number, string>
  groupsLoaded: boolean
  channelsByID: Record<string, ChannelDto>
  isAccessKey: boolean
  maxDurationMs: number
  onHoverAffinityKey: (affinityKey: string | null) => void
  onFilterGroup: (groupId: number) => void
  onFilterCredential: (credentialId: number) => void
  onFilterClientModel: (clientModel: string) => void
  onFilterAffinityKey: (affinityKey: string | null) => void
  onOpenDetail: (requestId: string) => void
}

function responseLabel(log: RequestLogItemDto, t: TranslateLog): string {
  if (log.status === 'success') return t('monitor.logs.response.normal')
  if (log.status === 'error') {
    return log.stream && log.status_code === 200
      ? t('monitor.logs.response.streamError')
      : t('monitor.logs.response.errorWithCode', { code: log.status_code })
  }
  return t(`monitor.logs.status.${log.status}`)
}

function responseMeta(log: RequestLogItemDto, t: TranslateLog): string {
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
}

function affinityTooltip(log: RequestLogItemDto, t: TranslateLog): string {
  return [
    t('monitor.logs.affinitySourceLabel', {
      source: t(`monitor.logs.affinitySource.${log.affinity_source}`),
    }),
    t('monitor.logs.affinityStateLabel', {
      state: t(`monitor.logs.affinityState.${log.affinity_state}`),
    }),
    log.continuity_hit ? t('monitor.logs.continuityHit') : '',
    log.affinity_hit ? t('monitor.logs.drawer.affinity') : '',
  ]
    .filter(Boolean)
    .join('\n')
}

function reasoningLabel(log: RequestLogItemDto, locale: string, t: TranslateLog): string {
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
}

function cacheRate(log: RequestLogItemDto, formatter: Intl.NumberFormat): string {
  const rate = cacheHitRate(log.cache_read_tokens, log.input_tokens)
  return rate === null ? '—' : formatter.format(rate)
}

function cacheTooltip(
  log: RequestLogItemDto,
  locale: string,
  rateLabel: string,
  t: TranslateLog,
): string {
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
  details.push(`${t('monitor.logs.tokens.cacheHitRate')} ${rateLabel}`)
  details.push(t('monitor.logs.tokens.cacheRecordedHint'))
  return details.join('\n')
}

export interface LogRowDerived {
  responseLabel: string
  responseMeta: string
  modelConsistencyTooltip: string
  modelConsistencyLabel: string
  showAffinityObservation: boolean
  affinityTooltip: string
  reasoningLabel: string
  cacheRateLabel: string
  cacheTooltip: string
  timingPrimary: string
  costLabel: string
  costState: string
  usageState: ReturnType<typeof requestLogUsageDisplayState>
  cacheAvailable: boolean
  partialUsage: string
  cacheLabel: string
  thinkingLabel: string
  outputRate: string
  responseTip: string
  responseTipVisible: boolean
  statusTone: 'success' | 'error' | 'warning' | 'neutral'
}

export function deriveLogRow(
  log: RequestLogItemDto,
  locale: string,
  cacheRateFormatter: Intl.NumberFormat,
  t: TranslateLog,
): LogRowDerived {
  const rateLabel = cacheRate(log, cacheRateFormatter)
  const costState = requestLogCostDisplayState(log)
  const usageState = requestLogUsageDisplayState(log)
  const cacheAvailable = log.usage_state === 'complete' || hasRequestLogCache(log)
  return {
    responseLabel: responseLabel(log, t),
    responseMeta: responseMeta(log, t),
    modelConsistencyTooltip: t(
      log.model_consistency === 'mismatch'
        ? 'monitor.logs.modelConsistency.mismatchTooltip'
        : 'monitor.logs.modelConsistency.unknownTooltip',
      {
        upstream: log.upstream_model ?? '—',
        reported: log.upstream_reported_model ?? t('monitor.logs.modelConsistency.notObserved'),
      },
    ),
    modelConsistencyLabel: t(
      log.model_consistency === 'mismatch'
        ? 'monitor.logs.modelConsistency.mismatchLabel'
        : 'monitor.logs.modelConsistency.unknownLabel',
    ),
    showAffinityObservation:
      log.affinity_hit ||
      log.continuity_hit ||
      log.affinity_source !== 'none' ||
      log.affinity_state !== 'no_signal',
    affinityTooltip: affinityTooltip(log, t),
    reasoningLabel: reasoningLabel(log, locale, t),
    cacheRateLabel: rateLabel,
    cacheTooltip: cacheTooltip(log, locale, rateLabel, t),
    timingPrimary: formatLogProviderTiming(log),
    costState,
    costLabel:
      costState === 'complete' ? formatEstimatedCost(log.estimated_cost_nano_usd, locale) : '—',
    usageState,
    cacheAvailable,
    partialUsage: log.usage_state === 'partial' ? t('monitor.logs.tokens.partial') : '',
    cacheLabel: cacheAvailable
      ? `${t('monitor.logs.tokens.cacheHitRate')} ${rateLabel}`
      : t('monitor.logs.tokens.cacheUnavailable'),
    thinkingLabel: t('monitor.logs.tokens.thinkingCompact', {
      count: log.thinking_tokens == null ? '—' : formatLogTokenCount(log.thinking_tokens, locale),
    }),
    outputRate: formatLogOutputRate(log, locale),
    responseTip: requestLogResponseTooltip(log, t),
    responseTipVisible: requestLogResponseTooltipVisible(log),
    statusTone:
      log.status === 'success'
        ? 'success'
        : log.status === 'error'
          ? 'error'
          : log.status === 'incomplete'
            ? 'warning'
            : 'neutral',
  }
}
export function createCacheRateFormatter(locale: string): Intl.NumberFormat {
  return new Intl.NumberFormat(locale, {
    style: 'percent',
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })
}
