import {
  Badge,
  Button,
  Code,
  HStack,
  Icon,
  IconButton,
  StatusDot,
  Text,
  Tooltip,
  VStack,
} from '@astryxdesign/core'
import {
  ArrowRight,
  CircleAlert,
  CircleHelp,
  CircleOff,
  Info,
  Magnet,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react'

import type { RequestLogItemDto } from '@shared/control/resources/request-logs'
import { requestLogProtocolLabel } from '@shared/domain/monitor/log-format'
import { cacheHitRate } from '@shared/lib/cache-rate'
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

function affinityHue(key: string): 'h0' | 'h1' | 'h2' | 'h3' {
  const last = key.charCodeAt(key.length - 1) || 0
  const idx = last % 4
  if (idx === 0) return 'h0'
  if (idx === 1) return 'h1'
  if (idx === 2) return 'h2'
  return 'h3'
}

function clientRoleTone(model: string): 'leader' | 'translator' | 'rpg' | 'worker' | 'default' {
  const lower = model.toLowerCase()
  if (lower.includes('leader')) return 'leader'
  if (lower.includes('translator')) return 'translator'
  if (lower.includes('rpg')) return 'rpg'
  if (lower.includes('worker')) return 'worker'
  return 'default'
}

function cleanReasoningEffort(label: string): string {
  return label
    .replace(/^\[|\]$/g, '')
    .replace(/^effort\//i, '')
    .trim()
}

function formatAlignedCost(nanoUsd: string, fallback: string): string {
  const parsed = Number(nanoUsd) / 1e9
  if (!Number.isFinite(parsed) || parsed < 0) return fallback
  if (parsed === 0) return fallback
  if (parsed >= 0.0001) return `$${parsed.toFixed(4)}`
  return fallback
}

const badgeVariants = {
  error: 'error',
  warning: 'warning',
  neutral: 'neutral',
} as const
const badgeIcons = {
  error: CircleOff,
  warning: CircleAlert,
  neutral: CircleHelp,
} as const

function NonOkBadge({ tone, label }: { tone: 'error' | 'warning' | 'neutral'; label: string }) {
  const ToneIcon: LucideIcon = badgeIcons[tone]
  return (
    <Text as="span" data-log-nonok-badge={tone}>
      <Badge variant={badgeVariants[tone]} icon={<Icon icon={ToneIcon} size="xsm" />} label={label} />
    </Text>
  )
}

export function TimeCell({
  log,
  newDay,
  ctx,
}: {
  log: RequestLogItemDto
  newDay: boolean
  ctx: LogRowContext
}) {
  const t = useT()
  return (
    <VStack gap={0.5} align="start" data-log-time-cell="">
      <HStack align="center" gap={1.5} wrap="wrap" data-log-time-top="">
        <Text as="span" type="supporting" data-log-clock="">
          <time
            dateTime={formatISOInstant(log.completed_at_ms)}
            title={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
            aria-label={`${formatLocalInstantWithSeconds(log.completed_at_ms)} · ${currentTimeZone()}`}
            tabIndex={0}
          >
            {formatLogTime(log.completed_at_ms)}
          </time>
        </Text>
        {newDay && (
          <Text as="span" type="supporting" color="secondary" data-log-day="">
            {formatLogDay(log.completed_at_ms)}
          </Text>
        )}
      </HStack>
      {!ctx.isAccessKey && log.affinity_key !== null && (
        <Tooltip content={log.affinity_key}>
          <Button
            label={t('monitor.logs.filterAffinityKey', { value: log.affinity_key })}
            variant="ghost"
            size="sm"
            data-testid="logs-affinity-key-filter"
            data-log-aff-chip=""
            onPointerEnter={() => ctx.onHoverAffinityKey(log.affinity_key)}
            onPointerLeave={() => ctx.onHoverAffinityKey(null)}
            onFocus={() => ctx.onHoverAffinityKey(log.affinity_key)}
            onBlur={() => ctx.onHoverAffinityKey(null)}
            onClick={() => ctx.onFilterAffinityKey(log.affinity_key)}
          >
            <HStack as="span" align="center" gap={1}>
              <Text as="span" aria-hidden="true" data-log-aff-dot={affinityHue(log.affinity_key)}>
                {''}
              </Text>
              <Text as="span" data-log-aff-code="">
                {log.affinity_key.slice(-6)}
              </Text>
            </HStack>
          </Button>
        </Tooltip>
      )}
    </VStack>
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
  const effort = reasoningLabel !== '' ? cleanReasoningEffort(reasoningLabel) : ''
  return (
    <VStack gap={1} align="start" data-log-model-cell="">
      <HStack gap={1.5} align="center" data-log-model-chain="">
        {log.client_model ? (
          <Tooltip content={log.client_model}>
            <Button
              label={t('monitor.logs.filterModel', { name: log.client_model })}
              variant="ghost"
              size="sm"
              data-testid="logs-list__model"
              data-log-role={clientRoleTone(log.client_model)}
              onClick={() => log.client_model !== null && ctx.onFilterClientModel(log.client_model)}
            >
              {log.client_model}
            </Button>
          </Tooltip>
        ) : (
          <Code data-testid="logs-list__model">—</Code>
        )}
        {log.upstream_model !== null && log.upstream_model !== log.client_model && (
          <>
            <Text as="span" aria-hidden="true" data-log-model-arrow="">
              →
            </Text>
            <Tooltip content={log.upstream_model}>
              <Text
                as="span"
                type="supporting"
                maxLines={1}
                data-testid="logs-list__model-mapping"
                data-log-upstream=""
              >
                {log.upstream_model}
              </Text>
            </Tooltip>
          </>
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
      <HStack gap={1.5} align="center" wrap="wrap" data-log-proto-row="">
        <Tooltip content={log.protocol}>
          <Text
            as="span"
            type="supporting"
            data-testid="logs-list__protocol"
            data-log-proto-pill=""
            tabIndex={0}
          >
            {requestLogProtocolLabel(log.protocol)}
          </Text>
        </Tooltip>
        {effort !== '' && (
          <Tooltip content={reasoningLabel}>
            <Text as="span" type="supporting" color="secondary" data-log-effort="">
              {effort}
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
  const statusEl =
    statusTone === 'success' ? (
      <HStack as="span" align="center" gap={1.5} data-log-ok-line="">
        <StatusDot variant="success" label={responseLabel} aria-hidden="true" />
        <Text as="span" type="supporting" weight="medium">
          {responseLabel}
        </Text>
      </HStack>
    ) : (
      <NonOkBadge tone={statusTone} label={responseLabel} />
    )
  return (
    <VStack gap={0.5} align="start" data-log-resp="" data-log-row-tone={statusTone}>
      <HStack gap={1} align="center">
        {responseTipVisible ? (
          <Tooltip content={responseTip}>
            <Text as="span" type="inherit">
              {statusEl}
            </Text>
          </Tooltip>
        ) : (
          statusEl
        )}
        {showAffinityObservation && (
          <Tooltip content={affinityTooltip}>
            <Text
              as="span"
              type="supporting"
              color="secondary"
              tabIndex={0}
              aria-label={affinityTooltip}
              data-log-hit-icon=""
            >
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
          <Text
            as="span"
            type="supporting"
            color="secondary"
            maxLines={1}
            data-testid="logs-list__response-meta"
            data-log-err-reason=""
          >
            {responseMeta}
          </Text>
        </Tooltip>
      )}
    </VStack>
  )
}

export function CostCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const t = useT()
  const { costLabel, costState } = derived
  const costNum = costState === 'complete' ? Number(log.estimated_cost_nano_usd) / 1e9 : 0
  const hitRate = cacheHitRate(log.cache_read_tokens, log.input_tokens)
  const isSpike = costState === 'complete' && costNum >= 0.5
  const isColdSpike = isSpike && hitRate !== null && hitRate < 0.2
  const display =
    costState === 'complete' ? formatAlignedCost(log.estimated_cost_nano_usd, costLabel) : '—'

  return (
    <VStack align="end" gap={0.5} data-log-cost="" data-log-spike={isSpike ? '' : undefined}>
      <HStack gap={1} align="center" justify="end">
        <Tooltip content={costLabel}>
          <Text
            as="span"
            type="supporting"
            maxLines={1}
            data-log-cost-val={costState !== 'complete' ? 'na' : isSpike ? 'spike' : ''}
            data-tone={costState !== 'complete' ? 'warning' : undefined}
          >
            {display}
          </Text>
        </Tooltip>
        <PricingModeIndicator
          mode={log.pricing_mode}
          contextThresholdTokens={log.context_threshold_tokens}
        />
      </HStack>
      {isColdSpike && (
        <Text as="span" data-log-cost-tag="">
          {t('monitor.logs.columns.costSpikeTag')}
        </Text>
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
        data-log-open-btn=""
        label={t('monitor.logs.details')}
        icon={<Icon icon={ArrowRight} size="sm" />}
        onClick={() => ctx.onOpenDetail(log.request_id)}
      />
    </HStack>
  )
}
