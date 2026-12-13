import { useMemo } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type {
  RequestLogDetailDto,
  RequestLogPricingLineDto,
} from '@shared/control/resources/request-logs'
import {
  requestLogCostDisplayState,
  requestLogUsageDisplayState,
} from '@shared/domain/monitor/log-format'
import { formatReceiptFormulaLine } from '@shared/domain/monitor/receipt-formula'
import { formatCacheHitRate } from '@shared/lib/cache-rate'
import { formatEstimatedCost, formatExactNanoUSD } from '@shared/lib/format'

import type { MessageId } from '@shared/i18n/message-ids'

export type LogDetailCost = ReturnType<typeof useLogDetailCost>

export interface LogDetailCostInput {
  log: RequestLogDetailDto | undefined
  channels: Record<string, ChannelDto> | undefined
  locale: string
  t: (id: MessageId, values?: Record<string, string | number>) => string
}

export function useLogDetailCost({ log, channels, locale, t }: LogDetailCostInput) {
  const usageDisplayState = log ? requestLogUsageDisplayState(log) : 'not_applicable'
  const costDisplayState = log ? requestLogCostDisplayState(log) : 'not_applicable'
  const receipt =
    log?.attempts.find((attempt) => attempt.committed && attempt.pricing_receipt)
      ?.pricing_receipt ??
    log?.attempts.find((attempt) => attempt.pricing_receipt)?.pricing_receipt ??
    undefined

  function channelDefinition(channelID: string | null | undefined): ChannelDto | null {
    if (!channelID) return null
    return channels?.[channelID] ?? null
  }

  const pricingIdentity = receipt
    ? `${channels?.[receipt.rule.channel_id]?.name.trim() || receipt.rule.channel_id} · ${receipt.rule.model_id}`
    : '—'

  const cacheRows =
    !log || usageDisplayState !== 'reported'
      ? []
      : [
          { label: t('monitor.logs.tokens.cacheRead'), value: log.cache_read_tokens },
          { label: t('monitor.logs.tokens.cacheWrite5m'), value: log.cache_write_5m_tokens },
          { label: t('monitor.logs.tokens.cacheWrite1h'), value: log.cache_write_1h_tokens },
          { label: t('monitor.logs.tokens.cacheWrite'), value: log.cache_write_unknown_tokens },
        ].filter(({ value }) => value !== '0')

  const cacheRateLabel =
    !log || cacheRows.length === 0
      ? '—'
      : formatCacheHitRate(log.cache_read_tokens, log.input_tokens, locale)

  const formula = useMemo(() => {
    const lines = receipt?.line_items ?? []
    const formatLine = (line: RequestLogPricingLineDto) => formatReceiptFormulaLine(line, locale)
    const input = lines
      .filter((line) => line.code !== 'output')
      .map(formatLine)
      .join(' + ')
    const output = lines
      .filter((line) => line.code === 'output')
      .map(formatLine)
      .join(' + ')
    return { input: input || '—', output: output || '—' }
  }, [receipt, locale])

  const usageStateLabel = !log
    ? '—'
    : t(`monitor.logs.drawer.usage.state.${log.usage_state}` as MessageId)

  const costStateLabel =
    costDisplayState === 'complete'
      ? t('monitor.logs.drawer.usage.costState.priced')
      : t(`monitor.logs.drawer.usage.costState.${costDisplayState}` as MessageId)

  const costAmountLabel = (() => {
    if (!log) return '—'
    if (costDisplayState === 'complete') {
      return formatEstimatedCost(log.estimated_cost_nano_usd, locale)
    }
    if (costDisplayState === 'unpriced') return t('monitor.logs.cost.unpriced')
    return t('monitor.logs.cost.not_applicable')
  })()

  const receiptTotalLabel = receipt ? formatExactNanoUSD(receipt.total_nano_usd, locale) : ''

  return {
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
  }
}
