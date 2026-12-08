import { useRef } from 'react'

import type { MessageId } from '@shared/i18n/message-ids'

import { connectionMappingBlockedFor, draftProxyFor } from './newGroupImportDraft'
import { type DiscoveryRefs } from './newGroupImportDiscovery'
import {
  buildAliasEditorLabels,
  buildDiscoveryDrawerLabels,
  computeImportStepStates,
  computeImportValidation,
} from './newGroupImportValidation'
import type { useNewGroupImportState, useNewGroupImportFields } from './useNewGroupImportState'

export function useNewGroupImportOperationStatus({
  createSnap,
}: Pick<ReturnType<typeof useNewGroupImportState>, 'createSnap'>) {
  const payloadLocked = createSnap.operation !== null
  const mutationPending = createSnap.pending
  const activeSnap = createSnap.operation ? createSnap : null
  const mutationOutcome = activeSnap?.outcome ?? null
  const operationNoticeKey: MessageId | '' = !mutationOutcome
    ? ''
    : mutationOutcome.kind === 'reconciling'
      ? 'import.operation.reconciling'
      : mutationOutcome.kind === 'indeterminate'
        ? 'import.operation.indeterminate'
        : mutationOutcome.kind === 'failed' && mutationOutcome.reason === 'retryable-precondition'
          ? 'import.operation.waiting'
          : mutationOutcome.kind === 'failed' && mutationOutcome.reason === 'expired-known'
            ? 'import.operation.expired'
            : ''
  const operationResourceIdentity =
    mutationOutcome?.kind === 'failed' && mutationOutcome.reason === 'expired-known'
      ? mutationOutcome.resource_identity
      : ''
  const canRetryOperation = activeSnap?.canRetry ?? false

  return {
    payloadLocked,
    mutationPending,
    operationNoticeKey,
    operationResourceIdentity,
    canRetryOperation,
  }
}

export function useNewGroupDiscoveryRefs() {
  // Hook calls must stay as bare statements: inside the object literal the
  // React Compiler memoizes the whole object and skips the useRef calls on
  // every render after the first, breaking hook order.
  const controller = useRef<AbortController | undefined>(undefined)
  const requestIdentity = useRef(0)
  const panelRun = useRef(false)
  const rediscoverBaseURL = useRef<string | null>(null)
  const discoveryRefs: DiscoveryRefs = {
    controller,
    requestIdentity,
    panelRun,
    rediscoverBaseURL,
  }

  return { discoveryRefs }
}

export function newGroupImportPresentation({
  draft,
  selectedChannel,
  connectionUnsupported,
  t,
  mutationPending,
  payloadLocked,
  discoveryErrorKey,
  siteAccessToken,
  serverModelConflicts,
  visibleModelInvalidIndexes,
  revealAllModelErrors,
  credentialValidation,
  errorKey,
  paramTouched,
}: Pick<
  ReturnType<typeof useNewGroupImportState>,
  'draft' | 't' | 'siteAccessToken' | 'credentialValidation' | 'errorKey'
> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    | 'selectedChannel'
    | 'connectionUnsupported'
    | 'discoveryErrorKey'
    | 'serverModelConflicts'
    | 'visibleModelInvalidIndexes'
    | 'revealAllModelErrors'
    | 'paramTouched'
  > &
  Pick<ReturnType<typeof useNewGroupImportOperationStatus>, 'mutationPending' | 'payloadLocked'>) {
  const { override: draftProxyOverride, error: proxyErrorKey } = draftProxyFor(
    draft,
    selectedChannel,
  )
  const connectionMappingBlocked = connectionMappingBlockedFor(
    draft,
    selectedChannel,
    connectionUnsupported,
  )
  const proxyErrorKeyForValidation = proxyErrorKey ? t(proxyErrorKey as MessageId) : ''
  const validation = computeImportValidation({
    draft,
    siteAccessToken,
    selectedChannel,
    proxyError: proxyErrorKeyForValidation,
    connectionMappingBlocked,
    serverModelConflicts,
    visibleModelInvalidIndexes,
    revealAllModelErrors,
    credentialValidation,
    errorKey,
    payloadLocked,
    mutationPending,
    paramTouched,
    t,
  })
  const {
    credentialCount,
    invalidCredential,
    credentialInputError,

    paramErrors,
    visibleParamError,
    paramsError,
    structuredCredentials,
    modelConflicts,
    modelValidity,
    hasVisibleModelErrors,
    submissionErrorMessage,

    submitBlockedReason,
    canDiscover,
    canCreate,
    currentModelIDs,
    summary,
  } = validation
  const stepStates = computeImportStepStates({
    draft,
    selectedChannel,
    paramsError,
    visibleParamError,
    credentialCount,
    credentialInputError,
    invalidCredential,
    credentialValidation,
    structuredCredentials,
    hasVisibleModelErrors,
    t,
  })
  const {
    channelStepState,
    channelStepSummary,
    credentialStepState,
    credentialStepTitle,
    credentialStepSummary,
    modelStepState,
    modelStepSummary,
  } = stepStates
  const createStatusTitle = mutationPending
    ? t('import.steps.create.creating')
    : payloadLocked
      ? t('import.steps.create.checking')
      : canCreate
        ? summary
        : t('import.steps.create.incomplete')
  const createStatusDescription = mutationPending
    ? t('import.steps.create.creatingDescription')
    : payloadLocked
      ? t('import.steps.create.checkingDescription')
      : !canCreate
        ? submitBlockedReason
        : draft.name.trim()
          ? t('import.steps.create.readyDescription', { name: draft.name.trim() })
          : t('import.steps.create.autoNameDescription')
  const discoveryError = discoveryErrorKey ? t(discoveryErrorKey) : ''
  const aliasEditorLabels = buildAliasEditorLabels(t)
  const discoveryDrawerLabels = buildDiscoveryDrawerLabels(t)
  return {
    draftProxyOverride,
    connectionMappingBlocked,
    paramErrors,
    visibleParamError,
    modelConflicts,
    modelValidity,
    hasVisibleModelErrors,
    submissionErrorMessage,
    canDiscover,
    canCreate,
    currentModelIDs,
    channelStepState,
    channelStepSummary,
    credentialStepState,
    credentialStepTitle,
    credentialStepSummary,
    modelStepState,
    modelStepSummary,
    createStatusTitle,
    createStatusDescription,
    discoveryError,
    aliasEditorLabels,
    discoveryDrawerLabels,
  }
}
