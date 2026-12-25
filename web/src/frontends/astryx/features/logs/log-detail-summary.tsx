import { Badge, Card, Code, Divider, Grid, Heading, HStack, Stack, Text, VStack } from '@astryxdesign/core'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import { formatLogDuration } from '@shared/domain/monitor/log-format'
import { pagePath } from '@shared/routing/page-routes'

import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { stringifySharedRouteSearch } from '../../app/search-codec'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import { errorMessageNeedsDisclosure, timingColor } from './log-detail-drawer-model'

export interface ParsedDispatchSummary {
  staticCode: string
  capacityBlocked: boolean
  reasons: Array<[string, number]>
}

const knownDispatchReasonCodes = new Set([
  'access_key_disabled',
  'access_key_expired',
  'protocol_filtered',
  'model_filtered',
  'model_required_by_filter',
  'operation_unsupported',
  'native_route_required',
  'no_route_target',
  'group_disabled',
  'entry_disabled',
  'websocket_disabled',
  'group_filtered',
  'no_available_group',
  'no_credentials',
  'entry_weight_zero',
  'credential_blacklisted',
  'credential_cooldown',
  'credential_not_allowed',
  'no_available_credential',
  'entry_blacklisted',
  'entry_cooldown',
  'tier_demoted',
  'entry_capacity_skipped',
  'entry_skipped',
  'group_skipped',
  'already_tried',
  'capacity_full',
])

export function parseDispatchReasonSummary(raw: string | undefined): ParsedDispatchSummary | null {
  if (!raw) return null
  try {
    const parsed = JSON.parse(raw) as {
      static?: unknown
      capacity_blocked?: unknown
      reasons?: unknown
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null
    const staticCode =
      typeof parsed.static === 'string' && knownDispatchReasonCodes.has(parsed.static)
        ? parsed.static
        : ''
    const capacityBlocked = parsed.capacity_blocked === true
    const reasons: Array<[string, number]> = []
    if (parsed.reasons && typeof parsed.reasons === 'object' && !Array.isArray(parsed.reasons)) {
      for (const [code, count] of Object.entries(parsed.reasons as Record<string, unknown>)) {
        if (
          knownDispatchReasonCodes.has(code) &&
          typeof count === 'number' &&
          Number.isSafeInteger(count) &&
          count > 0
        ) {
          reasons.push([code, count])
        }
      }
      reasons.sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])))
    }
    if (staticCode === '' && !capacityBlocked && reasons.length === 0) return null
    return { staticCode, capacityBlocked, reasons }
  } catch {
    return null
  }
}

function DispatchReasonSummary({ raw, clientModel }: { raw: string; clientModel: string | null }) {
  const t = useT()
  const dispatchSummary = parseDispatchReasonSummary(raw)
  if (dispatchSummary === null) return null
  const scheduleModel = clientModel?.trim() ?? ''
  return (
    <VStack gap={2} paddingBlockStart={2}>
      <Divider />
      <Text as="p" display="block" type="label" color="secondary">
        {t('monitor.logs.dispatchReasonTitle')}
      </Text>
      {dispatchSummary.staticCode !== '' && (
        <Text as="p" display="block" type="supporting">
          {t('monitor.logs.dispatchReasonStaticLabel', {
            reason: t(
              `monitor.logs.dispatchReasonCodes.${dispatchSummary.staticCode}` as MessageId,
            ),
          })}
        </Text>
      )}
      {(dispatchSummary.capacityBlocked || dispatchSummary.reasons.length > 0) && (
        <Stack direction="horizontal" wrap="wrap" gap={1.5}>
          {dispatchSummary.capacityBlocked && (
            <Badge variant="warning" label={t('monitor.logs.dispatchReasonCodes.capacity_full')} />
          )}
          {dispatchSummary.reasons.map(([code, count]) => (
            <Badge
              key={code}
              variant={code === 'capacity_full' ? 'warning' : 'neutral'}
              label={t('monitor.logs.dispatchReasonCount', {
                reason: t(`monitor.logs.dispatchReasonCodes.${code}` as MessageId),
                count,
              })}
            />
          ))}
        </Stack>
      )}
      {scheduleModel !== '' && (
        <HStack>
          <RouteLink
            to={`${pagePath('schedule')}${stringifySharedRouteSearch({ schedule_model: scheduleModel })}`}
          >
            {t('monitor.logs.dispatchReasonInspectSchedule')} →
          </RouteLink>
        </HStack>
      )}
    </VStack>
  )
}

export interface LogDetailSummaryProps {
  log: RequestLogDetailDto
  selfScoped: boolean
  keyReasonText: string
  keyReasonLabel: string
  keyReasonCode: string
  requestErrorCode: string
  errorMessageExpanded: boolean
  setErrorMessageExpanded: (value: boolean | ((value: boolean) => boolean)) => void
}

export function LogDetailSummary(props: LogDetailSummaryProps) {
  const t = useT()
  const {
    log,
    selfScoped,
    keyReasonText,
    keyReasonLabel,
    keyReasonCode,
    requestErrorCode,
    errorMessageExpanded,
    setErrorMessageExpanded,
  } = props
  return (
    <VStack as="section" gap={3} paddingBlock={4} data-testid="log-detail__section">
      <Divider />
      <Heading level={3}>{t('monitor.logs.drawer.summary')}</Heading>
      <Grid columns={{ minWidth: 180, max: 2 }} gap={3}>
        <VStack gap={0.5}>
          <Text as="span" type="label" color="secondary">
            {t('monitor.logs.drawer.status')}
          </Text>
          <Text as="span" type="supporting">
            {t(`monitor.logs.status.${log.status}` as MessageId)}
            {log.status_code ? ` · ${log.status_code}` : ''}
          </Text>
        </VStack>
        {!selfScoped && (
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.attemptCount')}
            </Text>
            <Text as="span" type="supporting">
              {log.attempt_count}
            </Text>
          </VStack>
        )}
        {log.stream && (
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.drawer.requestFirstResponse')}
            </Text>
            <Text as="span" type="supporting" color={timingColor(log.feedback_status)}>
              {log.first_response_ms === null ? '—' : formatLogDuration(log.first_response_ms)}
            </Text>
          </VStack>
        )}
        <VStack gap={0.5}>
          <Text as="span" type="label" color="secondary">
            {t('monitor.logs.drawer.requestDuration')}
          </Text>
          <Text as="span" type="supporting" color={timingColor(log.feedback_status)}>
            {formatLogDuration(log.duration_ms)}
          </Text>
        </VStack>
        {log.affinity_outcome !== undefined && log.affinity_outcome !== 'none' && (
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.affinityOutcomeTitle')}
            </Text>
            <Text as="span" type="supporting">
              {t(`monitor.logs.affinityOutcome.${log.affinity_outcome}` as MessageId)}
            </Text>
          </VStack>
        )}
        {log.affinity_fallback_reason !== undefined && log.affinity_fallback_reason !== 'none' && (
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.affinityFallbackReasonTitle')}
            </Text>
            <Text as="span" type="supporting">
              {t(
                `monitor.logs.affinityFallbackReason.${log.affinity_fallback_reason}` as MessageId,
              )}
            </Text>
          </VStack>
        )}
        {log.retry_stop_reason !== undefined && log.retry_stop_reason !== 'none' && (
          <VStack gap={0.5}>
            <Text as="span" type="label" color="secondary">
              {t('monitor.logs.retryStopReasonTitle')}
            </Text>
            <Text as="span" type="supporting">
              {t(`monitor.logs.retryStopReason.${log.retry_stop_reason}` as MessageId)}
            </Text>
          </VStack>
        )}
      </Grid>
      {!selfScoped && (
        <DispatchReasonSummary raw={log.dispatch_reason_summary} clientModel={log.client_model} />
      )}
      {keyReasonText !== '' && (
        <Card variant="red" padding={3}>
          <VStack gap={1.5}>
            <Text as="p" display="block" type="label" color="secondary">
              {keyReasonLabel}
            </Text>
            <Text
              as="p"
              display="block"
              type="supporting"
              maxLines={
                !errorMessageExpanded && errorMessageNeedsDisclosure(keyReasonText) ? 3 : undefined
              }
            >
              {keyReasonText}
            </Text>
            {errorMessageNeedsDisclosure(keyReasonText) && (
              <HStack>
                <ErrorMessageToggle
                  expanded={errorMessageExpanded}
                  onClick={() => setErrorMessageExpanded(!errorMessageExpanded)}
                />
              </HStack>
            )}
            {keyReasonCode !== '' && (
              <HStack align="center" gap={2} wrap="wrap">
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.drawer.errorCode')}
                </Text>
                <Code>{keyReasonCode}</Code>
              </HStack>
            )}
            {requestErrorCode !== '' && (
              <HStack align="center" gap={2} wrap="wrap">
                <Text as="span" type="label" color="secondary">
                  {t('monitor.logs.drawer.requestErrorCode')}
                </Text>
                <Code>{requestErrorCode}</Code>
              </HStack>
            )}
          </VStack>
        </Card>
      )}
    </VStack>
  )
}
