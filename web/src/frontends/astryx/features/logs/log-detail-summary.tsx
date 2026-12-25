import { Divider, Heading, VStack } from '@astryxdesign/core'

import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'

import { useT } from '../../app/i18n'
import { DispatchReasonSummary } from './log-detail-summary-parts'
import { SummaryErrorCard, SummaryGrid } from './log-detail-summary-fields'

const SUMMARY_TITLE = 'monitor.logs.drawer.summary'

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
  const t = useT()
  return (
    <VStack as="section" gap={3} paddingBlock={4} data-testid="log-detail__section">
      <Divider />
      <Heading level={3}>{t(SUMMARY_TITLE)}</Heading>
      <SummaryGrid log={log} selfScoped={selfScoped} />
      {!selfScoped && (
        <DispatchReasonSummary raw={log.dispatch_reason_summary} clientModel={log.client_model} />
      )}
      {keyReasonText !== '' && (
        <SummaryErrorCard
          t={t}
          keyReasonText={keyReasonText}
          keyReasonLabel={keyReasonLabel}
          keyReasonCode={keyReasonCode}
          requestErrorCode={requestErrorCode}
          errorMessageExpanded={errorMessageExpanded}
          setErrorMessageExpanded={setErrorMessageExpanded}
        />
      )}
    </VStack>
  )
}
