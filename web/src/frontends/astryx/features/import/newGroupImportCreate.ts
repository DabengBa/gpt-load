import { ApiError } from '@shared/http/errors'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  createGroup,
  readCredentialValidationData,
  type GroupCreateRequest,
} from '@shared/control/resources/groups'

import { readModelNameConflicts } from '@shared/domain/models/model-draft'

import { pagePath } from '@shared/routing/page-routes'
import {
  buildCreateBody as buildCreateBodyFor,
  cloneDraft,
  sameTargetConflict,
} from './newGroupImportDraft'
import type { useNewGroupImportState, useNewGroupImportFields } from './useNewGroupImportState'
import type {
  newGroupImportPresentation,
  useNewGroupImportOperationStatus,
} from './newGroupImportPresentation'
import type { newGroupConnectionMapping, newGroupDiscoveryReset } from './newGroupImportEditing'

export function newGroupCreateExecution({
  setCompleted,
  setSiteAccessToken,
  setDraft,
  services,
  createOperation,
  queryClient,
  mountedRef,
  toast,
  t,
  unsavedChanges,
  navigate,
  setCredentialValidation,
  setErrorKey,
  setErrorFocusToken,
  apiClient,
  setConflict,
  setServerModelConflicts,
  setRevealAllModelErrors,
}: Pick<
  ReturnType<typeof useNewGroupImportState>,
  | 'setCompleted'
  | 'setSiteAccessToken'
  | 'setDraft'
  | 'services'
  | 'createOperation'
  | 'queryClient'
  | 'mountedRef'
  | 'toast'
  | 't'
  | 'navigate'
  | 'setCredentialValidation'
  | 'setErrorKey'
  | 'apiClient'
> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    | 'unsavedChanges'
    | 'setErrorFocusToken'
    | 'setConflict'
    | 'setServerModelConflicts'
    | 'setRevealAllModelErrors'
  >) {
  async function finishSuccess(groupID: number): Promise<void> {
    setCompleted(true)
    setSiteAccessToken('')
    setDraft((current) => ({ ...current, credentials: '' }))
    services.importRecovery.clear()
    createOperation.reset()

    await applyInvalidationPlan(queryClient, mutationInvalidationPlans.group.create)
    if (!mountedRef.current) return
    toast.show({
      message: t('group.settings.savedFeedback'),
      tone: 'success',
      duration: 4_000,
    })
    await unsavedChanges.runWithoutPrompt(() =>
      navigate({ to: `${pagePath('groups')}/${groupID}` }),
    )
  }

  async function reportSubmissionError(key: string): Promise<void> {
    setCredentialValidation(null)
    setErrorKey(key)
    setErrorFocusToken((token) => token + 1)
  }

  async function executeCreateOperation(): Promise<void> {
    if (!createOperation.getSnapshot().operation) return
    setErrorKey('')
    setCredentialValidation(null)
    const outcome = await createOperation.execute((operation, signal) =>
      createGroup(apiClient, operation.payload.request, operation.idempotencyKey, signal),
    )
    if (!outcome) return
    if (outcome.kind === 'confirmed') {
      await finishSuccess(outcome.value.group_id)
      return
    }
    if (!mountedRef.current || outcome.kind !== 'failed' || outcome.reason !== 'rejected') return
    const cause = createOperation.getSnapshot().lastError
    const targetConflict = sameTargetConflict(cause)
    if (targetConflict) {
      setConflict(targetConflict)
      return
    }
    if (cause instanceof ApiError && cause.code === 'MODEL_NAME_CONFLICT') {
      const conflicts = readModelNameConflicts(cause.data)
      if (conflicts.length) {
        setServerModelConflicts(conflicts)
        setRevealAllModelErrors(true)
        createOperation.reset()
        setErrorFocusToken((token) => token + 1)
        return
      }
    }
    if (cause instanceof ApiError && cause.code === 'VALIDATION_FAILED') {
      const validation = readCredentialValidationData(cause.data)
      if (validation) {
        setCredentialValidation(validation)
        createOperation.reset()
        setErrorFocusToken((token) => token + 1)
        return
      }
    }
    createOperation.reset()
    await reportSubmissionError(
      cause instanceof ApiError && cause.code === 'SINGLE_CREDENTIAL_REQUIRED'
        ? 'import.credentials.tooMany'
        : 'import.createFailed',
    )
  }

  return { executeCreateOperation }
}

export function newGroupCreateActions({
  draft,
  siteAccessToken,
  draftProxyOverride,
  ensureConnectionMapping,
  canCreate,
  cancelDiscovery,
  setConflict,
  setErrorKey,
  setServerModelConflicts,
  owner,
  executeCreateOperation,
  createOperation,
  conflict,
  mutationPending,
  unsavedChanges,
  services,
  setCompleted,
  navigate,
  payloadLocked,
  setCredentialValidation,
}: Pick<
  ReturnType<typeof useNewGroupImportState>,
  | 'draft'
  | 'siteAccessToken'
  | 'setErrorKey'
  | 'owner'
  | 'createOperation'
  | 'services'
  | 'setCompleted'
  | 'navigate'
  | 'setCredentialValidation'
> &
  Pick<ReturnType<typeof newGroupImportPresentation>, 'draftProxyOverride' | 'canCreate'> &
  Pick<ReturnType<typeof newGroupConnectionMapping>, 'ensureConnectionMapping'> &
  Pick<ReturnType<typeof newGroupDiscoveryReset>, 'cancelDiscovery'> &
  Pick<
    ReturnType<typeof useNewGroupImportFields>,
    'setConflict' | 'setServerModelConflicts' | 'conflict' | 'unsavedChanges'
  > &
  Pick<ReturnType<typeof newGroupCreateExecution>, 'executeCreateOperation'> &
  Pick<ReturnType<typeof useNewGroupImportOperationStatus>, 'mutationPending' | 'payloadLocked'>) {
  function buildCreateBody(confirmSameTarget: boolean): GroupCreateRequest {
    return buildCreateBodyFor(draft, siteAccessToken, draftProxyOverride, confirmSameTarget)
  }

  async function submitCreate(): Promise<void> {
    if (!ensureConnectionMapping()) return
    if (!canCreate) return
    cancelDiscovery()
    setConflict(null)
    setErrorKey('')
    setServerModelConflicts([])
    if (!owner.beginCreate(buildCreateBody(false), cloneDraft(draft))) return
    await executeCreateOperation()
  }

  async function submitSeparateGroup(): Promise<void> {
    const current = createOperation.getSnapshot().operation
    if (!current || !conflict || mutationPending) return
    const displayedConflict = conflict
    const payload = structuredClone(current.payload)
    createOperation.reset()
    if (
      !owner.beginCreate(
        {
          ...payload.request,
          confirm_same_target: true,
        },
        payload.draft,
      )
    ) {
      return
    }
    await executeCreateOperation()
    setConflict((current) => (current === displayedConflict ? null : current))
  }

  async function manageGroup(groupID: number): Promise<void> {
    if (mutationPending || !(await unsavedChanges.confirmDiscard())) return
    returnToEdit()
    services.importRecovery.clear()
    setCompleted(true)
    await unsavedChanges.runWithoutPrompt(() =>
      navigate({ to: `${pagePath('groups')}/${groupID}` }),
    )
  }

  async function retryOperation(): Promise<void> {
    if (createOperation.getSnapshot().operation) await executeCreateOperation()
  }

  async function abandonOperation(): Promise<void> {
    if (mutationPending || !payloadLocked) return
    if (!(await unsavedChanges.confirmDiscard()) || mutationPending) return
    createOperation.reset()
    setConflict(null)
    setServerModelConflicts([])
    setCredentialValidation(null)
    setErrorKey('')
  }

  function returnToEdit(): void {
    if (mutationPending) return
    createOperation.reset()

    setConflict(null)
    setCredentialValidation(null)
    setErrorKey('')
  }

  return {
    submitCreate,
    submitSeparateGroup,
    manageGroup,
    retryOperation,
    abandonOperation,
    returnToEdit,
  }
}
