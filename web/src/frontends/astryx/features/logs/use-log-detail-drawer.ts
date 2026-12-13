import { useCallback, useEffect, useRef, useState } from 'react'

import type { ChannelDto } from '@shared/control/resources/channels'
import type { ApiClient } from '@shared/http/client'
import type { RequestLogDetailDto } from '@shared/control/resources/request-logs'
import { requestLogFirstScreen } from '@shared/domain/monitor/log-format'
import type { MessageId } from '@shared/i18n/message-ids'

import type { LogDetailLabels } from './log-detail-labels'
import { useLogDetailLabels } from './log-detail-labels'
import { revealCredentialCopyValue } from './log-detail-credential-copy'
import type { LogDetailCost } from './log-detail-cost'
import { useLogDetailCost } from './log-detail-cost'
import {
  accessKeyLabel as accessKeyLabelOf,
  createAttemptReasonHelpers,
  finalGroupName as finalGroupNameOf,
  groupDeleted as groupDeletedOf,
  groupResolved as groupResolvedOf,
  logTranslator,
  resolveFinalAttempt,
  showAttemptOperation as showAttemptOperationOf,
} from './log-detail-drawer-model'

type Translate = (id: MessageId, values?: Record<string, string | number>) => string

export interface UseLogDetailDrawerInput {
  open: boolean
  requestId: string | undefined
  log: RequestLogDetailDto | undefined
  selfScoped: boolean
  groupNames: Record<number, string> | undefined
  groupsLoaded: boolean | undefined
  channels: Record<string, ChannelDto> | undefined
  apiClient: ApiClient
  locale: string
  t: Translate
}

export interface LogDetailDrawerState {
  errorMessageExpanded: boolean
  setErrorMessageExpanded: (value: boolean | ((value: boolean) => boolean)) => void
  expandedAttemptErrorMessages: Set<number>
  pendingAttemptErrorSequences: Set<number>
  keyReasonText: string
  keyReasonLabel: string
  keyReasonCode: string
  requestErrorCode: string
  drawerDescription: string
  labels: LogDetailLabels
  cost: LogDetailCost
  finalAttempt: RequestLogDetailDto['attempts'][number] | null
  finalGroupName: string | null
  finalChannel: ChannelDto | null
  groupDeleted: (groupID: number | null) => boolean
  groupResolved: (groupID: number | null) => boolean
  revealsCredential: boolean
  resolveCredentialCopyValue: () => Promise<string>
  attemptReasonText: (attempt: RequestLogDetailDto['attempts'][number]) => string
  attemptReasonLabel: (attempt: RequestLogDetailDto['attempts'][number]) => string
  attemptErrorCodeNeedsDetails: (attempt: RequestLogDetailDto['attempts'][number]) => boolean
  isFinalAttempt: (attempt: RequestLogDetailDto['attempts'][number]) => boolean
  showAttemptOperation: (attempt: RequestLogDetailDto['attempts'][number]) => boolean
  toggleAttemptErrorMessage: (sequence: number) => void
  accessKeyLabel: string
}

/** Classic watchers and derivation for LogDetailDrawer, isolated from rendering. */
export function useLogDetailDrawer({
  open,
  requestId,
  log,
  selfScoped,
  groupNames,
  groupsLoaded,
  channels,
  apiClient,
  locale,
  t,
}: UseLogDetailDrawerInput): LogDetailDrawerState {
  const [errorMessageExpanded, setErrorMessageExpanded] = useState(true)
  const [expandedAttemptErrorMessages, setExpandedAttemptErrorMessages] = useState<Set<number>>(
    () => new Set(),
  )

  const copyControllersRef = useRef(new Set<AbortController>())
  const abortCopies = useCallback(() => {
    for (const controller of copyControllersRef.current) controller.abort()
    copyControllersRef.current.clear()
  }, [])
  useEffect(() => abortCopies, [abortCopies])
  useEffect(() => {
    abortCopies()
  }, [requestId, abortCopies])
  useEffect(() => {
    if (!open) abortCopies()
  }, [open, abortCopies])

  const logRequestId = log?.request_id
  const pendingAttemptErrorSequences = new Set(log?.attempts.map(({ sequence }) => sequence) ?? [])
  const [seenLogRequestId, setSeenLogRequestId] = useState(logRequestId)
  if (logRequestId !== seenLogRequestId) {
    setSeenLogRequestId(logRequestId)
    setExpandedAttemptErrorMessages(pendingAttemptErrorSequences)
  }
  const [seenRequestId, setSeenRequestId] = useState(requestId)
  if (requestId !== seenRequestId) {
    setSeenRequestId(requestId)
    setErrorMessageExpanded(true)
    setExpandedAttemptErrorMessages(new Set())
  }
  const [wasOpen, setWasOpen] = useState(open)
  if (open !== wasOpen) {
    setWasOpen(open)
    if (open) {
      setErrorMessageExpanded(true)
      setExpandedAttemptErrorMessages(pendingAttemptErrorSequences)
    }
  }

  const finalAttempt = resolveFinalAttempt(log)
  const firstScreen = log ? requestLogFirstScreen(log, logTranslator(t)) : null
  const labels = useLogDetailLabels({ log, locale, t })
  const cost = useLogDetailCost({ log, channels, locale, t })
  const reasons = createAttemptReasonHelpers(log, t)

  const resolveCredentialCopyValue = useCallback((): Promise<string> => {
    if (!log) return Promise.resolve('')
    return revealCredentialCopyValue(apiClient, log, copyControllersRef.current)
  }, [apiClient, log])

  const toggleAttemptErrorMessage = useCallback((sequence: number): void => {
    setExpandedAttemptErrorMessages((current) => {
      const next = new Set(current)
      if (next.has(sequence)) next.delete(sequence)
      else next.add(sequence)
      return next
    })
  }, [])

  return {
    errorMessageExpanded,
    setErrorMessageExpanded,
    expandedAttemptErrorMessages,
    pendingAttemptErrorSequences,
    keyReasonText: firstScreen?.key_reason_text ?? '',
    keyReasonLabel: firstScreen?.key_reason_label ?? '',
    keyReasonCode: firstScreen?.key_reason_code ?? '',
    requestErrorCode: firstScreen?.request_error_code ?? '',
    drawerDescription: t(
      selfScoped ? 'monitor.logs.drawer.descriptionSelfScoped' : 'monitor.logs.drawer.description',
    ),
    labels,
    cost,
    finalAttempt,
    finalGroupName: finalGroupNameOf(log, groupNames),
    finalChannel: cost.channelDefinition(log?.channel_id),
    groupDeleted: (groupID) => groupDeletedOf(groupID, groupNames, groupsLoaded),
    groupResolved: (groupID) => groupResolvedOf(groupID, groupNames, groupsLoaded),
    revealsCredential: cost.channelDefinition(log?.channel_id) !== null,
    resolveCredentialCopyValue,
    attemptReasonText: reasons.reasonText,
    attemptReasonLabel: reasons.reasonLabel,
    attemptErrorCodeNeedsDetails: reasons.errorCodeNeedsDetails,
    isFinalAttempt: (attempt) => finalAttempt?.sequence === attempt.sequence,
    showAttemptOperation: (attempt) => showAttemptOperationOf(log, attempt),
    toggleAttemptErrorMessage,
    accessKeyLabel: accessKeyLabelOf(log, t),
  }
}
