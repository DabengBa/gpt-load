import * as stylex from '@stylexjs/stylex'
import { Badge, Button, IconButton, Tooltip, Icon, Stack, Text } from '@astryxdesign/core'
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
import type { ReactNode } from 'react'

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
import { styles as tableStyles } from './logs-table.styles'
import { styles as rowStyles } from './logs-table-row.styles'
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

function CellLabel({ children }: { children: ReactNode }) {
  return (
    <Text as="span" type="inherit" xstyle={rowStyles.cellLabel}>
      {children}
    </Text>
  )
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
  const t = useT()
  return (
    <Text
      as="div"
      type="inherit"
      display="block"
      xstyle={[tableStyles.cellInnerTime, rowStyles.time]}
    >
      <CellLabel>{t('monitor.logs.columns.time')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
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
      </Text>
    </Text>
  )
}

export function AffinityKeyCell({ log, ctx }: { log: RequestLogItemDto; ctx: LogRowContext }) {
  const t = useT()
  return (
    <Text
      as="div"
      type="inherit"
      display="block"
      xstyle={[tableStyles.cellInner, rowStyles.affinityKeyCell]}
    >
      <CellLabel>{t('monitor.logs.columns.affinityKey')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
        {log.affinity_key !== null ? (
          <Tooltip content={log.affinity_key}>
            <Button
              label={t('monitor.logs.filterAffinityKey', { value: log.affinity_key })}
              variant="ghost"
              size="sm"
              width="100%"
              data-testid="logs-affinity-key-filter"
              xstyle={[rowStyles.affinityKey, rowStyles.affinityKeyButton]}
              onClick={() => ctx.onFilterAffinityKey(log.affinity_key)}
            >
              …{log.affinity_key.slice(-6)}
            </Button>
          </Tooltip>
        ) : (
          <code {...stylex.props(rowStyles.affinityKey)}>—</code>
        )}
      </Text>
    </Text>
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
  const t = useT()
  const channel = log.channel_id === null ? null : (ctx.channelsByID[log.channel_id] ?? null)
  return (
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.route')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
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
      </Text>
    </Text>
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
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.modelProtocol')}</CellLabel>
      <Text as="span" type="inherit" xstyle={[rowStyles.cellValue, rowStyles.inline]}>
        {log.client_model ? (
          <Tooltip content={log.client_model}>
            <Button
              label={t('monitor.logs.filterModel', { name: log.client_model })}
              variant="ghost"
              size="sm"
              data-testid="logs-list__model"
              xstyle={[rowStyles.model, rowStyles.modelButton]}
              onClick={() => log.client_model !== null && ctx.onFilterClientModel(log.client_model)}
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
            <Text
              as="span"
              type="inherit"
              xstyle={rowStyles.modelMapping}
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
                  <Icon icon={TriangleAlert} size="sm" />
                ) : (
                  <Icon icon={CircleHelp} size="xsm" />
                )
              }
              xstyle={[
                rowStyles.hint,
                log.model_consistency === 'mismatch' && rowStyles.hintMismatch,
              ]}
            />
          </Tooltip>
        )}
      </Text>
      <Text as="span" type="inherit" xstyle={rowStyles.protocolLine}>
        <Tooltip content={log.protocol}>
          <Text
            as="span"
            type="inherit"
            xstyle={rowStyles.protocol}
            data-testid="logs-list__protocol"
            tabIndex={0}
          >
            {requestLogProtocolLabel(log.protocol)}
          </Text>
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
      </Text>
    </Text>
  )
}

export function ResponseCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const t = useT()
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
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.response')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
        <Text as="span" type="inherit" xstyle={rowStyles.responsePrimary}>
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
              <Text
                as="span"
                type="inherit"
                xstyle={[rowStyles.hint, rowStyles.hintCompact]}
                tabIndex={0}
                aria-label={affinityTooltip}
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
        </Text>
        {responseMeta !== '' && (
          <Tooltip content={responseTip}>
            <small {...stylex.props(rowStyles.responseMeta)} data-testid="logs-list__response-meta">
              {responseMeta}
            </small>
          </Tooltip>
        )}
      </Text>
    </Text>
  )
}

export function CostCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const t = useT()
  const { costLabel, costState } = derived
  return (
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.cost')}</CellLabel>
      <Text as="span" type="inherit" xstyle={[rowStyles.cellValue, rowStyles.costLine]}>
        <Tooltip content={costLabel}>
          <Text
            as="span"
            type="inherit"
            data-tone={costState !== 'complete' ? 'warning' : undefined}
            xstyle={[rowStyles.ellipsis, costState !== 'complete' && rowStyles.stateWarning]}
          >
            {costLabel}
          </Text>
        </Tooltip>
        <PricingModeIndicator
          mode={log.pricing_mode}
          contextThresholdTokens={log.context_threshold_tokens}
          xstyle={[rowStyles.hint, rowStyles.hintCompact]}
        />
      </Text>
    </Text>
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
  return (
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.tokens')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
        {usageState === 'reported' ? (
          <Text
            as="span"
            type="inherit"
            xstyle={rowStyles.tokenValues}
            data-testid="logs-list__token-values"
          >
            <Tooltip
              content={`${t('monitor.logs.tokens.input')}: ${formatLogTokenCount(log.input_tokens, locale)}\n${t('monitor.logs.tokens.output')}: ${formatLogTokenCount(log.output_tokens, locale)}`}
            >
              <Text as="span" type="inherit" xstyle={[rowStyles.tokenLine, rowStyles.ellipsis]}>
                {formatCompactLogTokenCount(log.input_tokens, locale)}
                <Text as="span" type="inherit" xstyle={rowStyles.tokenSeparator} aria-hidden>
                  /
                </Text>
                {formatCompactLogTokenCount(log.output_tokens, locale)}
              </Text>
            </Tooltip>
            <Text as="span" type="inherit" xstyle={rowStyles.tokenHints}>
              {log.thinking_tokens !== undefined && (
                <small
                  {...stylex.props(rowStyles.cacheState, rowStyles.tokenMetric)}
                  data-testid="log-thinking-tokens"
                  role="img"
                  aria-label={thinkingLabel}
                  title={thinkingLabel}
                >
                  <Icon icon={Brain} size="xsm" />
                  {log.thinking_tokens === null
                    ? '—'
                    : formatCompactLogTokenCount(log.thinking_tokens, locale)}
                </small>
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
                  icon={<Icon icon={Layers} size="xsm" />}
                  data-testid={cacheAvailable ? 'logs-list__cache-rate' : 'logs-list__cache-state'}
                  xstyle={[
                    rowStyles.hint,
                    rowStyles.cacheRate,
                    partialUsage ? rowStyles.hintMismatch : undefined,
                  ]}
                >
                  {cacheValue}
                </Button>
              </Tooltip>
            </Text>
          </Text>
        ) : (
          <>
            <Text
              as="span"
              type="inherit"
              xstyle={rowStyles.stateWarning}
              data-testid="logs-list__state"
              data-tone="warning"
            >
              —
            </Text>
            <small {...stylex.props(rowStyles.cacheState)} data-testid="logs-list__cache-state">
              {t(
                log.usage_state === 'not_applicable'
                  ? 'monitor.logs.filters.usageState.not_applicable'
                  : 'monitor.logs.tokens.cacheUnavailable',
              )}
            </small>
          </>
        )}
      </Text>
    </Text>
  )
}

export function TimingCell({ log, derived }: { log: RequestLogItemDto; derived: LogRowDerived }) {
  const t = useT()
  const { timingPrimary, outputRate } = derived
  return (
    <Text as="div" type="inherit" display="block" xstyle={tableStyles.cellInner}>
      <CellLabel>{t('monitor.logs.columns.timing')}</CellLabel>
      <Text as="span" type="inherit" xstyle={rowStyles.cellValue}>
        <Tooltip content={timingPrimary}>
          <Text
            as="span"
            type="inherit"
            data-testid="logs-list__timing"
            data-tone={
              log.feedback_status === 'slow' || log.feedback_status === 'faulty'
                ? log.feedback_status
                : undefined
            }
            xstyle={[
              rowStyles.ellipsis,
              log.feedback_status === 'slow'
                ? rowStyles.timingSlow
                : log.feedback_status === 'faulty'
                  ? rowStyles.timingFaulty
                  : null,
            ]}
          >
            {timingPrimary}
          </Text>
        </Tooltip>
        {outputRate !== '—' && (
          <Tooltip content={outputRate}>
            <small {...stylex.props(rowStyles.timingMeta)}>{outputRate}</small>
          </Tooltip>
        )}
      </Text>
    </Text>
  )
}

export function ActionCell({ log, ctx }: { log: RequestLogItemDto; ctx: LogRowContext }) {
  const t = useT()
  return (
    <Stack xstyle={rowStyles.action}>
      <Text as="span" type="inherit" xstyle={rowStyles.actionLabel}>
        {t('monitor.logs.columns.actions')}
      </Text>
      <Text as="span" type="inherit" xstyle={[rowStyles.cellValue, rowStyles.actionValue]}>
        <IconButton
          id={`log-details-${log.request_id}`}
          variant="ghost"
          size="sm"
          label={t('monitor.logs.details')}
          icon={<Icon icon={ArrowRight} size="sm" />}
          onClick={() => ctx.onOpenDetail(log.request_id)}
        />
      </Text>
    </Stack>
  )
}
