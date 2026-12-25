import { ApiError, InvalidResponseError } from '@shared/http/errors'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import {
  importGroupCredentials,
  readCredentialValidationData,
} from '@shared/control/resources/groups'
import { pagePath } from '@shared/routing/page-routes'
import { parsePositiveRouteInteger } from '@shared/routing/route-query'
import { serializeImportRouteQuery } from '@shared/routing/import-route'

import { beginBaseURLTest, runExistingGroupBaseURLTest } from './existingGroupImportBaseURLTest'
import { isRejectedValidationError, selectorPlaceholder } from './existingGroupImportModel'
import type { ExistingGroupImportModel } from './useExistingGroupImportState'

type ImportOperation = ExistingGroupImportModel['operation']

function createBaseURLTestStarter({
  apiClient,
  selectedGroup,
  baseURLTestable,
  payloadLocked,
  credential,
  baseURLTestPending,
  baseURLTestControllerRef,
  baseURLTestIdentityRef,
  baseURLTestSignature,
  setBaseURLTestState,
  setBaseURLTestStatus,
}: ExistingGroupImportModel) {
  return function startBaseURLTest(): void {
    if (
      !selectedGroup ||
      !baseURLTestable ||
      payloadLocked ||
      credential === null ||
      baseURLTestPending
    ) {
      return
    }
    const request = { group_id: selectedGroup.id, credentials: credential }
    baseURLTestControllerRef.current?.abort()
    const controller = new AbortController()
    baseURLTestControllerRef.current = controller
    const identity = ++baseURLTestIdentityRef.current
    setBaseURLTestStatus(null)
    setBaseURLTestState(beginBaseURLTest(baseURLTestSignature))
    void runExistingGroupBaseURLTest(apiClient, request, controller, identity, {
      isCurrent: (currentIdentity, currentController) =>
        baseURLTestIdentityRef.current === currentIdentity &&
        baseURLTestControllerRef.current === currentController,
      clearController: (currentController) => {
        if (baseURLTestControllerRef.current === currentController) {
          baseURLTestControllerRef.current = undefined
        }
      },
      setSuggestion: (suggestion) => setBaseURLTestState((current) => ({ ...current, suggestion })),
      setStatus: setBaseURLTestStatus,
      setPending: (nextPending) =>
        setBaseURLTestState((current) => ({ ...current, pending: nextPending })),
    })
  }
}

function createGroupSelector({
  payloadLocked,
  setErrorKey,
  unsavedChanges,
  navigate,
}: Pick<
  ExistingGroupImportModel,
  'payloadLocked' | 'setErrorKey' | 'unsavedChanges' | 'navigate'
>) {
  return async function selectGroup(value: string): Promise<void> {
    if (payloadLocked) return
    setErrorKey('')
    const groupID = value === selectorPlaceholder ? undefined : parsePositiveRouteInteger(value)
    await unsavedChanges.runWithoutPrompt(() =>
      navigate({
        to: pagePath('import'),
        search: serializeImportRouteQuery({
          mode: 'existing',
          groupID,
          discoveryFilter: 'unadded',
        }),
      }),
    )
  }
}

async function runImportCredentials(
  apiClient: ExistingGroupImportModel['apiClient'],
  operation: ImportOperation,
) {
  return operation.execute(async (stableOperation, signal) => {
    const imported = await importGroupCredentials(
      apiClient,
      stableOperation.payload.groupID,
      { credential: stableOperation.payload.credentials },
      stableOperation.idempotencyKey,
      signal,
    )
    if (imported.group_id !== stableOperation.payload.groupID) {
      throw new InvalidResponseError()
    }
    return imported
  })
}

async function completeConfirmedImport(
  {
    queryClient,
    t,
    services,
    updateCredentials,
    operation,
    mountedRef,
    setCompleted,
    unsavedChanges,
    navigate,
  }: ExistingGroupImportModel,
  targetID: number,
): Promise<void> {
  setCompleted(true)
  updateCredentials('')
  services.importRecovery.clear()
  operation.reset()
  await applyInvalidationPlan(
    queryClient,
    mutationInvalidationPlans.group.importCredentials(targetID),
  )
  if (!mountedRef.current) return
  services.toast.show({
    message: t('group.settings.savedFeedback'),
    tone: 'success',
    duration: 4_000,
  })
  await unsavedChanges.runWithoutPrompt(() => navigate({ to: `${pagePath('groups')}/${targetID}` }))
}

export function useExistingGroupImportActions(model: ExistingGroupImportModel) {
  const { apiClient } = model

  const startBaseURLTest = createBaseURLTestStarter(model)
  const selectGroup = createGroupSelector(model)

  return {
    startBaseURLTest,
    selectGroup,
    executeImportOperation: () => executeImportOperation(apiClient, model),
    submit: () => submit(model),
    abandonOperation: () => abandonOperation(model),
  }
}

async function executeImportOperation(
  apiClient: ExistingGroupImportModel['apiClient'],
  model: ExistingGroupImportModel,
): Promise<void> {
  const { setErrorKey, setCredentialsSnapshot, setErrorFocusToken, operation, mountedRef } = model
  const current = operation.getSnapshot().operation
  if (!current) return
  setErrorKey('')
  setCredentialsSnapshot((current) => ({ ...current, validation: null }))
  const outcome = await runImportCredentials(apiClient, operation)
  if (!outcome) return
  if (outcome.kind === 'confirmed') {
    await completeConfirmedImport(model, current.payload.groupID)
    return
  }
  if (!mountedRef.current) return
  if (outcome.kind === 'failed' && outcome.reason === 'rejected') {
    const cause = operation.getSnapshot().lastError
    const validation = isRejectedValidationError(cause)
      ? readCredentialValidationData(cause.data)
      : null
    operation.reset()
    if (validation) setCredentialsSnapshot((current) => ({ ...current, validation }))
    else
      setErrorKey(
        cause instanceof ApiError && cause.code === 'SINGLE_CREDENTIAL_REQUIRED'
          ? 'import.existing.populated'
          : 'import.existing.importFailed',
      )
    setErrorFocusToken((token) => token + 1)
  }
}

async function submit(model: ExistingGroupImportModel): Promise<void> {
  const { targetGroupID, selectedGroup, canSubmit, owner, credentials } = model
  const groupID = targetGroupID
  if (groupID === undefined || !selectedGroup || !canSubmit) return
  if (
    !owner.beginImportCredentials({ groupID, credentials }, 'existing', {
      mode: 'existing',
      group_id: groupID,
      credentials,
    })
  ) {
    return
  }
  await executeImportOperation(model.apiClient, model)
}

async function abandonOperation(model: ExistingGroupImportModel): Promise<void> {
  const { pending, payloadLocked, unsavedChanges, operation, setCredentialsSnapshot, setErrorKey } =
    model
  if (pending || !payloadLocked) return
  if (!(await unsavedChanges.confirmDiscard()) || pending) return
  operation.reset()
  setCredentialsSnapshot((current) => ({ ...current, validation: null }))
  setErrorKey('')
}

export type ExistingGroupImportActions = ReturnType<typeof useExistingGroupImportActions>
