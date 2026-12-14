import * as stylex from '@stylexjs/stylex'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import { formatLogDuration } from '@shared/domain/monitor/log-format'

import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import { errorMessageNeedsDisclosure, timingTone } from './log-detail-drawer-model'
import { styles } from './log-detail-drawer.styles'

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
      <h3 {...stylex.props(styles.sectionTitle)}>{t('monitor.logs.drawer.summary')}</h3>
      <dl {...stylex.props(styles.grid)}>
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.status')}</dt>
          <dd {...stylex.props(styles.description)}>
            {t(`monitor.logs.status.${log.status}` as MessageId)}
            {log.status_code ? ` · ${log.status_code}` : ''}
          </dd>
        </div>
        {!selfScoped && (
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.attemptCount')}</dt>
            <dd {...stylex.props(styles.description)}>{log.attempt_count}</dd>
          </div>
        )}
        {log.stream && (
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.requestFirstResponse')}</dt>
            <dd {...stylex.props(styles.description, timingTone(log.feedback_status))}>
              {log.first_response_ms === null ? '—' : formatLogDuration(log.first_response_ms)}
            </dd>
          </div>
        )}
        <div {...stylex.props(styles.gridCell)}>
          <dt {...stylex.props(styles.term)}>{t('monitor.logs.drawer.requestDuration')}</dt>
          <dd {...stylex.props(styles.description, timingTone(log.feedback_status))}>
            {formatLogDuration(log.duration_ms)}
          </dd>
        </div>
        {log.affinity_outcome !== undefined && log.affinity_outcome !== 'none' && (
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.affinityOutcomeTitle')}</dt>
            <dd {...stylex.props(styles.description)}>
              {t(`monitor.logs.affinityOutcome.${log.affinity_outcome}` as MessageId)}
            </dd>
          </div>
        )}
        {log.affinity_fallback_reason !== undefined &&
          log.affinity_fallback_reason !== 'none' && (
            <div {...stylex.props(styles.gridCell)}>
              <dt {...stylex.props(styles.term)}>
                {t('monitor.logs.affinityFallbackReasonTitle')}
              </dt>
              <dd {...stylex.props(styles.description)}>
                {t(
                  `monitor.logs.affinityFallbackReason.${log.affinity_fallback_reason}` as MessageId,
                )}
              </dd>
            </div>
          )}
        {log.retry_stop_reason !== undefined && log.retry_stop_reason !== 'none' && (
          <div {...stylex.props(styles.gridCell)}>
            <dt {...stylex.props(styles.term)}>{t('monitor.logs.retryStopReasonTitle')}</dt>
            <dd {...stylex.props(styles.description)}>
              {t(`monitor.logs.retryStopReason.${log.retry_stop_reason}` as MessageId)}
            </dd>
          </div>
        )}
      </dl>
      {keyReasonText !== '' && (
        <div {...stylex.props(styles.errorMessage)}>
          <p {...stylex.props(styles.errorMessageLabel)}>{keyReasonLabel}</p>
          <p
            {...stylex.props(
              styles.errorMessageContent,
              !errorMessageExpanded &&
                errorMessageNeedsDisclosure(keyReasonText) &&
                styles.errorMessageCollapsed,
            )}
          >
            {keyReasonText}
          </p>
          {errorMessageNeedsDisclosure(keyReasonText) && (
            <ErrorMessageToggle
              expanded={errorMessageExpanded}
              onClick={() => setErrorMessageExpanded(!errorMessageExpanded)}
            />
          )}
          {keyReasonCode !== '' && (
            <p {...stylex.props(styles.errorMessageCode)}>
              <span>{t('monitor.logs.drawer.errorCode')}</span>
              <code {...stylex.props(styles.errorMessageCodeValue)}>{keyReasonCode}</code>
            </p>
          )}
          {requestErrorCode !== '' && (
            <p {...stylex.props(styles.errorMessageCode)}>
              <span>{t('monitor.logs.drawer.requestErrorCode')}</span>
              <code {...stylex.props(styles.errorMessageCodeValue)}>{requestErrorCode}</code>
            </p>
          )}
        </div>
      )}
    </section>
  )
}
