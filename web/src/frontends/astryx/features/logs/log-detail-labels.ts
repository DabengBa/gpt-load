import type {
  RequestLogAttemptDto,
  RequestLogDetailDto,
  RequestLogReasoningDto,
  RequestLogRouteMode,
} from '@shared/control/resources/request-logs'
import { formatRequestLogReasoning } from '@shared/domain/monitor/log-format'

import type { MessageId } from '@shared/i18n/message-ids'

export interface LogDetailLabels {
  operationLabel: (operation: RequestLogAttemptDto['operation']) => string
  upstreamProtocolLabel: (upstreamProtocol: RequestLogAttemptDto['upstream_protocol']) => string
  reasoningLabel: (reasoning: RequestLogReasoningDto | null) => string
  upstreamReasoningLabel: (
    reasoning: RequestLogAttemptDto['reasoning'],
    routeMode: RequestLogRouteMode | null,
  ) => string
  dispatchStateLabel: (attempt: RequestLogAttemptDto) => string
}

export function useLogDetailLabels({
  log,
  locale,
  t,
}: {
  log: RequestLogDetailDto | undefined
  locale: string
  t: (id: MessageId, values?: Record<string, string | number>) => string
}): LogDetailLabels {
  const logReasoning = log?.reasoning ?? null
  function operationLabel(operation: RequestLogAttemptDto['operation']): string {
    if (operation === null) return t('monitor.logs.protocolConversion.notRecorded')
    return t(`monitor.logs.operation.${operation}` as MessageId)
  }

  function upstreamProtocolLabel(
    upstreamProtocol: RequestLogAttemptDto['upstream_protocol'],
  ): string {
    if (upstreamProtocol === null) return t('monitor.logs.protocolConversion.notRecorded')
    return upstreamProtocol
  }

  function reasoningLabel(reasoning: RequestLogReasoningDto | null): string {
    const value = formatRequestLogReasoning(reasoning, locale)
    return value ? `[${value}]` : ''
  }

  function upstreamReasoningLabel(
    reasoning: RequestLogAttemptDto['reasoning'],
    routeMode: RequestLogRouteMode | null,
  ): string {
    return reasoningLabel(routeMode === 'converted' ? reasoning : (logReasoning ?? null))
  }

  function dispatchStateLabel(attempt: RequestLogAttemptDto): string {
    if (attempt.response_started) return t('monitor.logs.dispatchState.response_started')
    if (attempt.dispatch_state === null) return t('monitor.logs.protocolConversion.notRecorded')
    return t(`monitor.logs.dispatchState.${attempt.dispatch_state}` as MessageId)
  }

  return {
    operationLabel,
    upstreamProtocolLabel,
    reasoningLabel,
    upstreamReasoningLabel,
    dispatchStateLabel,
  }
}
