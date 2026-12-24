import * as stylex from '@stylexjs/stylex'
import { Badge, Heading, Text } from '@astryxdesign/core'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import { formatLogDuration } from '@shared/domain/monitor/log-format'
import { pagePath } from '@shared/routing/page-routes'

import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'
import { RouteLink } from '../../app/route-link'
import { stringifySharedRouteSearch } from '../../app/search-codec'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import { errorMessageNeedsDisclosure, timingTone } from './log-detail-drawer-model'
import { styles } from './log-detail-drawer.styles'

const dispatchStyles = stylex.create({
  box: {
    display: 'grid',
    gap: 'var(--space-2)',
    marginTop: 'var(--space-2)',
    paddingTop: 'var(--space-2)',
    borderTopWidth: '1px',
    borderTopStyle: 'dashed',
    borderTopColor: 'var(--color-border-subtle)',
  },
  badges: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 'var(--space-1-5)',
  },
  link: {
    color: 'var(--color-action)',
    fontSize: 'var(--text-xs)',
    fontWeight: 600,
    textDecoration: 'underline',
    textUnderlineOffset: '2px',
    justifySelf: 'start',
  },
})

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
    <Text as="div" type="inherit" display="block" xstyle={dispatchStyles.box}>
      <Text as="p" display="block" xstyle={styles.errorMessageLabel}>
        {t('monitor.logs.dispatchReasonTitle')}
      </Text>
      {dispatchSummary.staticCode !== '' && (
        <Text as="p" display="block" xstyle={styles.description}>
          {t('monitor.logs.dispatchReasonStaticLabel', {
            reason: t(
              `monitor.logs.dispatchReasonCodes.${dispatchSummary.staticCode}` as MessageId,
            ),
          })}
        </Text>
      )}
      {(dispatchSummary.capacityBlocked || dispatchSummary.reasons.length > 0) && (
        <Text as="div" type="inherit" display="block" xstyle={dispatchStyles.badges}>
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
        </Text>
      )}
      {scheduleModel !== '' && (
        <RouteLink
          to={`${pagePath('schedule')}${stringifySharedRouteSearch({ schedule_model: scheduleModel })}`}
          {...stylex.props(dispatchStyles.link)}
        >
          {t('monitor.logs.dispatchReasonInspectSchedule')} →
        </RouteLink>
      )}
    </Text>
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
    <section {...stylex.props(styles.section)} data-testid="log-detail__section">
      <Heading level={3} xstyle={styles.sectionTitle}>
        {t('monitor.logs.drawer.summary')}
      </Heading>
      <dl {...stylex.props(styles.grid)}>
        <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.status')}</dt>
          <dd {...stylex.props(styles.description)}>
            {t(`monitor.logs.status.${log.status}` as MessageId)}
            {log.status_code ? ` · ${log.status_code}` : ''}
          </dd>
        </Text>
        {!selfScoped && (
          <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.attemptCount')}</dt>
            <dd {...stylex.props(styles.description)}>{log.attempt_count}</dd>
          </Text>
        )}
        {log.stream && (
          <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.requestFirstResponse')}</dt>
            <dd {...stylex.props(styles.description, timingTone(log.feedback_status))}>
              {log.first_response_ms === null ? '—' : formatLogDuration(log.first_response_ms)}
            </dd>
          </Text>
        )}
        <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.requestDuration')}</dt>
          <dd {...stylex.props(styles.description, timingTone(log.feedback_status))}>
            {formatLogDuration(log.duration_ms)}
          </dd>
        </Text>
        {log.affinity_outcome !== undefined && log.affinity_outcome !== 'none' && (
          <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.affinityOutcomeTitle')}</dt>
            <dd {...stylex.props(styles.description)}>
              {t(`monitor.logs.affinityOutcome.${log.affinity_outcome}` as MessageId)}
            </dd>
          </Text>
        )}
        {log.affinity_fallback_reason !== undefined && log.affinity_fallback_reason !== 'none' && (
          <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.affinityFallbackReasonTitle')}</dt>
            <dd {...stylex.props(styles.description)}>
              {t(
                `monitor.logs.affinityFallbackReason.${log.affinity_fallback_reason}` as MessageId,
              )}
            </dd>
          </Text>
        )}
        {log.retry_stop_reason !== undefined && log.retry_stop_reason !== 'none' && (
          <Text as="div" type="inherit" display="block" xstyle={styles.gridCell}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.retryStopReasonTitle')}</dt>
            <dd {...stylex.props(styles.description)}>
              {t(`monitor.logs.retryStopReason.${log.retry_stop_reason}` as MessageId)}
            </dd>
          </Text>
        )}
      </dl>
      {!selfScoped && (
        <DispatchReasonSummary raw={log.dispatch_reason_summary} clientModel={log.client_model} />
      )}
      {keyReasonText !== '' && (
        <Text as="div" type="inherit" display="block" xstyle={styles.errorMessage}>
          <Text as="p" display="block" xstyle={styles.errorMessageLabel}>
            {keyReasonLabel}
          </Text>
          <Text
            as="p"
            display="block"
            xstyle={[
              styles.errorMessageContent,
              !errorMessageExpanded &&
                errorMessageNeedsDisclosure(keyReasonText) &&
                styles.errorMessageCollapsed,
            ]}
          >
            {keyReasonText}
          </Text>
          {errorMessageNeedsDisclosure(keyReasonText) && (
            <ErrorMessageToggle
              expanded={errorMessageExpanded}
              onClick={() => setErrorMessageExpanded(!errorMessageExpanded)}
            />
          )}
          {keyReasonCode !== '' && (
            <Text as="p" display="block" xstyle={styles.errorMessageCode}>
              <Text as="span" type="inherit">{t('monitor.logs.drawer.errorCode')}</Text>
              <code {...stylex.props(styles.errorMessageCodeValue)}>{keyReasonCode}</code>
            </Text>
          )}
          {requestErrorCode !== '' && (
            <Text as="p" display="block" xstyle={styles.errorMessageCode}>
              <Text as="span" type="inherit">{t('monitor.logs.drawer.requestErrorCode')}</Text>
              <code {...stylex.props(styles.errorMessageCodeValue)}>{requestErrorCode}</code>
            </Text>
          )}
        </Text>
      )}
    </section>
  )
}
