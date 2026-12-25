import { Card, Code, Grid, HStack, Text, VStack } from '@astryxdesign/core'
import type { ReactNode } from 'react'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import { formatLogDuration } from '@shared/domain/monitor/log-format'
import type { MessageId } from '@shared/i18n/message-ids'
import { useT } from '../../app/i18n'
import { ErrorMessageToggle } from './log-detail-drawer-parts'
import { errorMessageNeedsDisclosure, timingColor } from './log-detail-drawer-model'

function SummaryField({ label, children }: { label: string; children: ReactNode }) {
  return (
    <VStack gap={0.5}>
      <Text as="span" type="label" color="secondary">
        {label}
      </Text>
      <Text as="span" type="supporting">
        {children}
      </Text>
    </VStack>
  )
}

export function SummaryGrid({
  log,
  selfScoped,
}: {
  log: RequestLogDetailDto
  selfScoped: boolean
}) {
  const t = useT()
  return (
    <Grid columns={{ minWidth: 180, max: 2 }} gap={3}>
      <SummaryField label={t('monitor.logs.drawer.status')}>
        {t(`monitor.logs.status.${log.status}` as MessageId)}
        {log.status_code ? ` · ${log.status_code}` : ''}
      </SummaryField>
      {!selfScoped && (
        <SummaryField label={t('monitor.logs.drawer.attemptCount')}>
          {log.attempt_count}
        </SummaryField>
      )}
      {log.stream && (
        <SummaryField label={t('monitor.logs.drawer.requestFirstResponse')}>
          <Text as="span" type="supporting" color={timingColor(log.feedback_status)}>
            {log.first_response_ms === null ? '—' : formatLogDuration(log.first_response_ms)}
          </Text>
        </SummaryField>
      )}
      <SummaryField label={t('monitor.logs.drawer.requestDuration')}>
        <Text as="span" type="supporting" color={timingColor(log.feedback_status)}>
          {formatLogDuration(log.duration_ms)}
        </Text>
      </SummaryField>
      {log.affinity_outcome !== undefined && log.affinity_outcome !== 'none' && (
        <SummaryField label={t('monitor.logs.affinityOutcomeTitle')}>
          {t(`monitor.logs.affinityOutcome.${log.affinity_outcome}` as MessageId)}
        </SummaryField>
      )}
      {log.affinity_fallback_reason !== undefined && log.affinity_fallback_reason !== 'none' && (
        <SummaryField label={t('monitor.logs.affinityFallbackReasonTitle')}>
          {t(`monitor.logs.affinityFallbackReason.${log.affinity_fallback_reason}` as MessageId)}
        </SummaryField>
      )}
      {log.retry_stop_reason !== undefined && log.retry_stop_reason !== 'none' && (
        <SummaryField label={t('monitor.logs.retryStopReasonTitle')}>
          {t(`monitor.logs.retryStopReason.${log.retry_stop_reason}` as MessageId)}
        </SummaryField>
      )}
    </Grid>
  )
}

export function SummaryErrorCard({
  t,
  keyReasonText,
  keyReasonLabel,
  keyReasonCode,
  requestErrorCode,
  errorMessageExpanded,
  setErrorMessageExpanded,
}: {
  t: ReturnType<typeof useT>
  keyReasonText: string
  keyReasonLabel: string
  keyReasonCode: string
  requestErrorCode: string
  errorMessageExpanded: boolean
  setErrorMessageExpanded: (value: boolean | ((value: boolean) => boolean)) => void
}) {
  return (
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
  )
}
