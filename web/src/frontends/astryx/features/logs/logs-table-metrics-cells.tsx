import { Button, HStack, Icon, Text, Tooltip, VStack } from '@astryxdesign/core'
import { Brain, Layers } from 'lucide-react'

import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import {
  formatCompactLogTokenCount,
  formatLogTokenCount,
} from '@shared/domain/monitor/log-format'
import { cacheHitRate } from '@shared/lib/cache-rate'

import { useT } from '../../app/i18n'
import type { LogRowContext, LogRowDerived } from './logs-table-row-model'

function widthBucket(value: number, max: number): number {
  if (max <= 0 || value <= 0) return 0
  return Math.max(1, Math.min(20, Math.round((value / max) * 20)))
}

function resolveCacheMeta(log: RequestLogItemDto, derived: LogRowDerived) {
  const rawRate = derived.cacheAvailable
    ? cacheHitRate(log.cache_read_tokens, log.input_tokens)
    : null
  const cacheTone =
    rawRate === null || rawRate <= 0 ? 'none' : rawRate >= 0.5 ? 'hot' : 'cold'
  return {
    cacheValue: derived.cacheAvailable ? derived.cacheRateLabel : '—',
    cacheTone,
    barBucket: rawRate === null ? 0 : widthBucket(rawRate, 1),
  } as const
}

function CacheIndicator({
  barBucket,
  cacheTone,
  cacheAvailable,
  partialUsage,
}: {
  barBucket: number
  cacheTone: 'none' | 'hot' | 'cold'
  cacheAvailable: boolean
  partialUsage: string
}) {
  if (barBucket > 0) {
    return (
      <HStack as="span" aria-hidden="true" data-log-cache-bar={cacheTone}>
        <Text as="span" data-w={String(barBucket)}>
          {''}
        </Text>
      </HStack>
    )
  }
  if (cacheAvailable && !partialUsage) {
    return (
      <HStack as="span" aria-hidden="true" data-log-cache-bar="none">
        <Text as="span">{''}</Text>
      </HStack>
    )
  }
  return <Icon icon={Layers} size="xsm" color={partialUsage ? 'warning' : 'secondary'} />
}

function ThinkingTokensStat({
  thinkingTokens,
  thinkingLabel,
  locale,
}: {
  thinkingTokens: string | null | undefined
  thinkingLabel: string
  locale: string
}) {
  if (thinkingTokens === undefined) return null
  return (
    <HStack
      as="span"
      gap={0.5}
      align="center"
      data-testid="log-thinking-tokens"
      role="img"
      aria-label={thinkingLabel}
    >
      <Icon icon={Brain} size="xsm" color="secondary" />
      <Text as="span" type="supporting" color="secondary">
        {thinkingTokens === null ? '—' : formatCompactLogTokenCount(thinkingTokens, locale)}
      </Text>
    </HStack>
  )
}

function CacheRateButton({
  derived,
  cacheTone,
  cacheValue,
  barBucket,
}: {
  derived: LogRowDerived
  cacheTone: 'none' | 'hot' | 'cold'
  cacheValue: string
  barBucket: number
}) {
  const t = useT()
  const { partialUsage, cacheAvailable, cacheTooltip, cacheLabel } = derived
  const tooltipContent = [partialUsage, cacheAvailable ? cacheTooltip : cacheLabel]
    .filter(Boolean)
    .join('\n')
  const buttonLabel = [
    cacheLabel,
    cacheAvailable && t('monitor.logs.tokens.cacheDetails'),
    partialUsage,
  ]
    .filter(Boolean)
    .join(' · ')
  return (
    <Tooltip content={tooltipContent} touchTrigger="tap">
      <Button
        label={buttonLabel}
        variant="ghost"
        size="sm"
        data-testid={cacheAvailable ? 'logs-list__cache-rate' : 'logs-list__cache-state'}
        data-log-cache-btn={cacheTone}
      >
        <HStack as="span" align="center" gap={1}>
          <CacheIndicator
            barBucket={barBucket}
            cacheTone={cacheTone}
            cacheAvailable={cacheAvailable}
            partialUsage={partialUsage}
          />
          <Text as="span" data-log-cache-val={cacheTone}>
            {cacheValue}
          </Text>
        </HStack>
      </Button>
    </Tooltip>
  )
}

function UnreportedTokensCell({ usageState }: { usageState: RequestLogItemDto['usage_state'] }) {
  const t = useT()
  const labelKey =
    usageState === 'not_applicable'
      ? 'monitor.logs.filters.usageState.not_applicable'
      : 'monitor.logs.tokens.cacheUnavailable'
  return (
    <VStack gap={0.5} align="end">
      <Text
        as="span"
        type="supporting"
        color="accent"
        data-testid="logs-list__state"
        data-tone="warning"
      >
        —
      </Text>
      <Text as="span" type="supporting" color="secondary" data-testid="logs-list__cache-state">
        {t(labelKey)}
      </Text>
    </VStack>
  )
}

export function TokensCell({
  log,
  locale,
  derived,
}: {
  log: RequestLogItemDto
  locale: string
  derived: LogRowDerived
}) {
  const t = useT()
  if (derived.usageState !== 'reported') {
    return <UnreportedTokensCell usageState={log.usage_state} />
  }
  const { cacheValue, cacheTone, barBucket } = resolveCacheMeta(log, derived)
  const tokenTooltip = `${t('monitor.logs.tokens.input')}: ${formatLogTokenCount(log.input_tokens, locale)}\n${t('monitor.logs.tokens.output')}: ${formatLogTokenCount(log.output_tokens, locale)}`

  return (
    <VStack gap={0.5} align="end" data-testid="logs-list__token-values" data-log-tokens="">
      <Tooltip content={tokenTooltip}>
        <Text as="span" type="supporting" maxLines={1} data-log-tok-line="">
          {formatCompactLogTokenCount(log.input_tokens, locale)}
          <Text as="span" type="supporting" color="secondary" aria-hidden data-log-tok-sep="">
            /
          </Text>
          <Text as="span" type="supporting" data-log-tok-out="">
            {formatCompactLogTokenCount(log.output_tokens, locale)}
          </Text>
        </Text>
      </Tooltip>
      <HStack gap={1} align="center" justify="end">
        <ThinkingTokensStat
          thinkingTokens={log.thinking_tokens}
          thinkingLabel={derived.thinkingLabel}
          locale={locale}
        />
        <CacheRateButton
          derived={derived}
          cacheTone={cacheTone}
          cacheValue={cacheValue}
          barBucket={barBucket}
        />
      </HStack>
    </VStack>
  )
}

function resolveLatencyMeta(log: RequestLogItemDto, outputRate: string, maxDurationMs: number) {
  const durMs = log.final_attempt_duration_ms ?? log.duration_ms ?? 0
  const isFaulty = log.status === 'error' || log.feedback_status === 'faulty'
  const latTone: 'fast' | 'warn' | 'slow' =
    isFaulty || durMs >= 25_000
      ? 'slow'
      : log.feedback_status === 'slow' || durMs >= 14_000
        ? 'warn'
        : 'fast'
  const tpsMatch = outputRate.match(/([\d.]+)/)
  const feedbackTone =
    log.feedback_status === 'slow' || log.feedback_status === 'faulty'
      ? log.feedback_status
      : undefined
  return {
    latBucket: widthBucket(durMs, maxDurationMs),
    isFaulty,
    latTone,
    feedbackTone,
    isFastRate: tpsMatch !== null && Number(tpsMatch[1]) >= 100,
  }
}

function LatencyRateMeta({
  outputRate,
  latBucket,
  latTone,
  isFaulty,
  isFastRate,
}: {
  outputRate: string
  latBucket: number
  latTone: 'fast' | 'warn' | 'slow'
  isFaulty: boolean
  isFastRate: boolean
}) {
  const t = useT()
  return (
    <HStack align="center" justify="end" gap={1} data-log-lat-meta={isFastRate ? 'fast' : ''}>
      {latBucket > 0 && (
        <HStack as="span" aria-hidden="true" data-log-lat-bar={latTone}>
          <Text as="span" data-w={String(latBucket)}>
            {''}
          </Text>
        </HStack>
      )}
      {outputRate !== '—' ? (
        <Tooltip content={outputRate}>
          <Text as="span" type="supporting" maxLines={1} data-log-tps="">
            {outputRate}
          </Text>
        </Tooltip>
      ) : (
        isFaulty && (
          <Text as="span" type="supporting" maxLines={1} data-log-tps="" data-log-lat-err="">
            {t('monitor.logs.status.error')}
          </Text>
        )
      )}
    </HStack>
  )
}

export function TimingCell({
  log,
  ctx,
  derived,
}: {
  log: RequestLogItemDto
  ctx: LogRowContext
  derived: LogRowDerived
}) {
  const { timingPrimary, outputRate } = derived
  const meta = resolveLatencyMeta(log, outputRate, ctx.maxDurationMs)
  return (
    <VStack gap={0.5} align="end" data-log-timing="">
      <Tooltip content={timingPrimary}>
        <Text
          as="span"
          type="supporting"
          maxLines={1}
          data-testid="logs-list__timing"
          data-log-lat={meta.latTone === 'slow' ? 'slow' : ''}
          data-tone={meta.feedbackTone}
        >
          {timingPrimary}
        </Text>
      </Tooltip>
      <LatencyRateMeta
        outputRate={outputRate}
        latBucket={meta.latBucket}
        latTone={meta.latTone}
        isFaulty={meta.isFaulty}
        isFastRate={meta.isFastRate}
      />
    </VStack>
  )
}
