import { Badge, Button, Code, HStack, Icon, IconButton, Text, Tooltip, VStack } from '@astryxdesign/core'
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

import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import {
  formatCompactLogTokenCount,
  formatLogTokenCount,
  requestLogProtocolLabel,
} from '@shared/domain/monitor/log-format'
import { formatISOInstant, formatLocalInstantWithSeconds } from '@shared/lib/format'
import { currentTimeZone } from '@shared/lib/time'

import { useT } from '../../app/i18n'
import type { LogRowContext, LogRowDerived } from './logs-table-row-model'
import { LogProtocolConversion } from './LogProtocolConversion'
import { LogRouteIdentity } from './LogRouteIdentity'
import { PricingModeIndicator } from './PricingModeIndicator'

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

export function createCacheRateFormatter(locale: string): Intl.NumberFormat {
  return new Intl.NumberFormat(locale, {
    style: 'percent',
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })
}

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
    <Badge variant={badgeVariants[tone]} icon={<Icon icon={ToneIcon} size="xsm" />} label={label} />
  )
}

export function TimeCell({ log, newDay }: { log: RequestLogItemDto; newDay: boolean }) {
  return (
    <VStack gap={0.5} align="start">
      {newDay && (
        <Text type="supporting" color="secondary">
          {formatLogDay(log.completed_at_ms)}
        </Text>
      )}
      <Text type="supporting">
        <time
          dateTime={formatISOInstant(log.completed_at_ms)}
          title={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
          aria-label={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
          tabIndex={0}
        >
          {formatLogTime(log.completed_at_ms)}
        </time>
      </Text>
    </VStack>
  )
}

export function AffinityKeyCell({ log, ctx }: { log: RequestLogItemDto; ctx: LogRowContext }) {
  const t = useT()
  return (
    <HStack align="center">
      {log.affinity_key !== null ? (
        <Tooltip content={log.affinity_key}>
          <Button
            label={t('monitor.logs.filterAffinityKey', { value: log.affinity_key })}
            variant="ghost"
            size="sm"
            data-testid="logs-affinity-key-filter"
            onClick={() => ctx.onFilterAffinityKey(log.affinity_key)}
          >
            <Code>…{log.affinity_key.slice(-6)}</Code>
          </Button>
        </Tooltip>
      ) : (
        <Code>—</Code>
      )}
    </HStack>
  )
}

export function RouteCell({
  log,
  ctx,
  groupName,
  groupDeleted,
}: {
  log: RequestLogItemDto
  ctx: LogRowContext
  groupName: string | null
  groupDeleted: boolean
}) {
  const channel = log.channel_id === null ? null : (ctx.channelsByID[log.channel_id] ?? null)
  return (
    <LogRouteIdentity
      groupId={log.group_id}
      groupName={groupName}
      providerUrl={log.group_id === null ? null : (ctx.groupProviderUrls[log.group_id] ?? null)}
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
  )
}

export function ModelProtocolCell({
  log,
  ctx,
  derived,
}: {
  log: RequestLogItemDto
  ctx: LogRowContext
  derived: LogRowDerived
}) {
  const t = useT()
  const { modelConsistencyTooltip, modelConsistencyLabel, reasoningLabel } = derived
  return (
    <VStack gap={0.5} align="start">
      <HStack gap={1} align="center" wrap="wrap">
        {log.client_model ? (
          <Tooltip content={log.client_model}>
            <Button
              label={t('monitor.logs.filterModel', { name: log.client_model })}
              variant="ghost"
              size="sm"
              data-testid="logs-list__model"
              onClick={() => log.client_model !== null && ctx.onFilterClientModel(log.client_model)}
            >
              {log.client_model}
            </Button>
          </Tooltip>
        ) : (
          <Code data-testid="logs-list__model">—</Code>
        )}
        {log.upstream_model !== null && log.upstream_model !== log.client_model && (
          <Tooltip content={log.upstream_model}>
            <Text
              as="span"
              type="supporting"
              color="secondary"
             
              maxLines={1}
              data-testid="logs-list__model-mapping"
            >
              -&gt;{log.upstream_model}
            </Text>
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
                  <Icon icon={TriangleAlert} size="sm" color="warning" />
                ) : (
                  <Icon icon={CircleHelp} size="xsm" color="secondary" />
                )
              }
            />
          </Tooltip>
        )}
      </HStack>
      <HStack gap={1} align="center" wrap="wrap">
        <Tooltip content={log.protocol}>
          <Text
            as="span"
            type="supporting"
            color="secondary"
            data-testid="logs-list__protocol"
            tabIndex={0}
          >
            {requestLogProtocolLabel(log.protocol)}
          </Text>
        </Tooltip>
        {reasoningLabel !== '' && (
          <Tooltip content={reasoningLabel}>
            <Text as="span" type="supporting" color="secondary">
              {reasoningLabel}
            </Text>
          </Tooltip>
        )}
        <LogProtocolConversion
          mode={log.route_mode}
          clientProtocol={log.protocol}
          upstreamProtocol={log.upstream_protocol}
        />
      </HStack>
    </VStack>
  )
}

export function ResponseCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const {
    responseTipVisible,
    responseTip,
    statusTone,
    responseLabel,
    showAffinityObservation,
    affinityTooltip,
    responseMeta,
  } = derived
  return (
    <VStack gap={0.5} align="start">
      <HStack gap={1} align="center">
        {responseTipVisible ? (
          <Tooltip content={responseTip}>
            <Text as="span" type="inherit">
              <StatusBadge tone={statusTone} label={responseLabel} />
            </Text>
          </Tooltip>
        ) : (
          <StatusBadge tone={statusTone} label={responseLabel} />
        )}
        {showAffinityObservation && (
          <Tooltip content={affinityTooltip}>
            <Text as="span" type="supporting" color="secondary" tabIndex={0} aria-label={affinityTooltip}>
              {log.affinity_hit ? (
                <Icon icon={Magnet} size="xsm" />
              ) : log.continuity_hit ? (
                <Icon icon={ArrowRight} size="xsm" />
              ) : (
                <Icon icon={Info} size="xsm" />
              )}
            </Text>
          </Tooltip>
        )}
      </HStack>
      {responseMeta !== '' && (
        <Tooltip content={responseTip}>
          <Text as="span" type="supporting" color="secondary" maxLines={1} data-testid="logs-list__response-meta">
            {responseMeta}
          </Text>
        </Tooltip>
      )}
    </VStack>
  )
}

export function CostCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const { costLabel, costState } = derived
  return (
    <HStack gap={1} align="center">
      <Tooltip content={costLabel}>
        <Text
          as="span"
          type="supporting"
         
          maxLines={1}
          color={costState !== 'complete' ? 'accent' : 'primary'}
          data-tone={costState !== 'complete' ? 'warning' : undefined}
        >
          {costLabel}
        </Text>
      </Tooltip>
      <PricingModeIndicator
        mode={log.pricing_mode}
        contextThresholdTokens={log.context_threshold_tokens}
      />
    </HStack>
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
  const {
    usageState,
    partialUsage,
    cacheAvailable,
    cacheTooltip,
    cacheLabel,
    thinkingLabel,
    cacheRateLabel,
  } = derived
  const cacheValue = cacheAvailable ? cacheRateLabel : '—'
  return usageState === 'reported' ? (
    <VStack gap={0.5} align="start" data-testid="logs-list__token-values">
      <Tooltip
        content={`${t('monitor.logs.tokens.input')}: ${formatLogTokenCount(log.input_tokens, locale)}\n${t('monitor.logs.tokens.output')}: ${formatLogTokenCount(log.output_tokens, locale)}`}
      >
        <Text as="span" type="supporting" maxLines={1}>
          {formatCompactLogTokenCount(log.input_tokens, locale)}
          <Text as="span" type="supporting" color="secondary" aria-hidden>
            /
          </Text>
          {formatCompactLogTokenCount(log.output_tokens, locale)}
        </Text>
      </Tooltip>
      <HStack gap={1} align="center">
        {log.thinking_tokens !== undefined && (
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
              {log.thinking_tokens === null
                ? '—'
                : formatCompactLogTokenCount(log.thinking_tokens, locale)}
            </Text>
          </HStack>
        )}
        <Tooltip
          content={[partialUsage, cacheAvailable ? cacheTooltip : cacheLabel]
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
            icon={<Icon icon={Layers} size="xsm" color={partialUsage ? 'warning' : 'secondary'} />}
            data-testid={cacheAvailable ? 'logs-list__cache-rate' : 'logs-list__cache-state'}
          >
            {cacheValue}
          </Button>
        </Tooltip>
      </HStack>
    </VStack>
  ) : (
    <VStack gap={0.5} align="start">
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
        {t(
          log.usage_state === 'not_applicable'
            ? 'monitor.logs.filters.usageState.not_applicable'
            : 'monitor.logs.tokens.cacheUnavailable',
        )}
      </Text>
    </VStack>
  )
}

export function TimingCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const { timingPrimary, outputRate } = derived
  return (
    <VStack gap={0.5} align="start">
      <Tooltip content={timingPrimary}>
        <Text
          as="span"
          type="supporting"
         
          maxLines={1}
          color={
            log.feedback_status === 'slow' || log.feedback_status === 'faulty'
              ? 'accent'
              : 'primary'
          }
          data-testid="logs-list__timing"
          data-tone={
            log.feedback_status === 'slow' || log.feedback_status === 'faulty'
              ? log.feedback_status
              : undefined
          }
        >
          {timingPrimary}
        </Text>
      </Tooltip>
      {outputRate !== '—' && (
        <Tooltip content={outputRate}>
          <Text as="span" type="supporting" color="secondary" maxLines={1}>
            {outputRate}
          </Text>
        </Tooltip>
      )}
    </VStack>
  )
}

export function ActionCell({ log, ctx }: { log: RequestLogItemDto; ctx: LogRowContext }) {
  const t = useT()
  return (
    <HStack justify="end" align="center">
      <IconButton
        id={`log-details-${log.request_id}`}
        variant="ghost"
        size="sm"
        label={t('monitor.logs.details')}
        icon={<Icon icon={ArrowRight} size="sm" />}
        onClick={() => ctx.onOpenDetail(log.request_id)}
      />
    </HStack>
  )
}
