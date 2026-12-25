import type { LucideIcon } from 'lucide-react'
import { CircleAlert, CircleCheck, CircleHelp, CircleOff } from 'lucide-react'
import type {
  RequestLogAttemptDto,
  RequestLogDetailDto,
  RequestLogFeedbackStatus,
  RequestLogStatus,
} from '@shared/control/resources/request-logs'
import type { MessageId } from '@shared/i18n/message-ids'
import {
  requestLogAttemptReasonSequences,
  requestLogAttemptReasonText,
} from '@shared/domain/monitor/log-format'

export type StatusTone = 'neutral' | 'success' | 'warning' | 'danger'

export const badgeVariants = {
  neutral: 'neutral',
  success: 'success',
  warning: 'warning',
  danger: 'error',
} as const

// Classic StatusBadge always renders a tone icon (12px at compact size).
export const badgeIcons: Record<StatusTone, LucideIcon> = {
  neutral: CircleHelp,
  success: CircleCheck,
  warning: CircleAlert,
  danger: CircleOff,
}

export function logTranslator(
  t: (id: MessageId, values?: Record<string, string | number>) => string,
) {
  return (key: string, named?: Record<string, string | number>) => t(key as MessageId, named)
}

export function statusTone(status: RequestLogStatus): StatusTone {
  if (status === 'success') return 'success'
  if (status === 'error') return 'danger'
  if (status === 'incomplete') return 'warning'
  return 'neutral'
}

export function attemptTone(attempt: RequestLogAttemptDto): 'success' | 'danger' | 'warning' {
  if (attempt.failure_category === 'ok') return 'success'
  return attempt.will_retry ? 'warning' : 'danger'
}

export function timingColor(
  status: RequestLogFeedbackStatus | null,
): 'accent' | 'primary' {
  if (status === 'slow' || status === 'faulty') return 'accent'
  return 'primary'
}

export function errorMessageNeedsDisclosure(message: string): boolean {
  return message.length > 240
}

export function resolveFinalAttempt(
  log: RequestLogDetailDto | undefined,
): RequestLogAttemptDto | null {
  if (log === undefined || log.attempts.length === 0) return null
  const reversed = [...log.attempts].reverse()
  return (
    reversed.find(
      (attempt) =>
        attempt.group_id === log.group_id &&
        attempt.channel_id === log.channel_id &&
        attempt.credential_id === log.credential_id,
    ) ?? reversed[0]
  )
}

export function accessKeyLabel(
  log: RequestLogDetailDto | undefined,
  t: (id: MessageId, values?: Record<string, string | number>) => string,
): string {
  const key = log?.access_key
  if (!key || key.id === 0) return '—'
  if (key.deleted) return t('monitor.logs.deletedRef', { id: key.id })
  return key.name ? `${key.name} · #${key.id}` : `#${key.id}`
}

export function finalGroupName(
  log: RequestLogDetailDto | undefined,
  groupNames: Record<number, string> | undefined,
): string | null {
  const groupID = log?.group_id
  if (groupID === null || groupID === undefined) return null
  return (
    [...(log?.attempts ?? [])].reverse().find(({ group_id }) => group_id === groupID)?.group_name ??
    groupNames?.[groupID] ??
    null
  )
}

export function groupDeleted(
  groupID: number | null,
  groupNames: Record<number, string> | undefined,
  groupsLoaded: boolean | undefined,
): boolean {
  return groupID !== null && groupsLoaded === true && groupNames?.[groupID] === undefined
}

export function groupResolved(
  groupID: number | null,
  groupNames: Record<number, string> | undefined,
  groupsLoaded: boolean | undefined,
): boolean {
  return groupID !== null && groupsLoaded === true && groupNames?.[groupID] !== undefined
}

export function showAttemptOperation(
  log: RequestLogDetailDto | undefined,
  attempt: RequestLogAttemptDto,
): boolean {
  const requestOperation = log?.operation ?? null
  return (
    attempt.operation !== null &&
    (requestOperation === null || attempt.operation !== requestOperation)
  )
}

export function createAttemptReasonHelpers(
  log: RequestLogDetailDto | undefined,
  t: (id: MessageId, values?: Record<string, string | number>) => string,
): {
  reasonText: (attempt: RequestLogAttemptDto) => string
  reasonLabel: (attempt: RequestLogAttemptDto) => string
  errorCodeNeedsDetails: (attempt: RequestLogAttemptDto) => boolean
} {
  const visible = log ? requestLogAttemptReasonSequences(log) : new Set<number>()
  const reasonText = (attempt: RequestLogAttemptDto): string =>
    visible.has(attempt.sequence) ? requestLogAttemptReasonText(attempt) : ''
  return {
    reasonText,
    reasonLabel: (attempt: RequestLogAttemptDto): string => {
      if (!visible.has(attempt.sequence)) return ''
      return attempt.error_summary.trim() !== ''
        ? t('monitor.logs.drawer.errorSummary')
        : t('monitor.logs.drawer.errorCode')
    },
    errorCodeNeedsDetails: (attempt: RequestLogAttemptDto): boolean => {
      const code = attempt.error_code.trim()
      return code !== '' && code !== reasonText(attempt).trim()
    },
  }
}
