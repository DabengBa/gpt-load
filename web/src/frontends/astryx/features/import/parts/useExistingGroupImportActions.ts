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

export function useExistingGroupImportActions(model: ExistingGroupImportModel) {
  const {
    apiClient,
    queryClient,
    navigate,
    t,
    owner,
    setErrorKey,
    credentials,
    setCredentialsSnapshot,
    setErrorFocusToken,
    pending,
    payloadLocked,
    operation,
    selectedGroup,
    targetGroupID,
    baseURLTestable,
    canSubmit,
    credential,
    unsavedChanges,
    baseURLTestControllerRef,
    baseURLTestIdentityRef,
    baseURLTestSignature,
    setBaseURLTestState,
    setBaseURLTestStatus,
    baseURLTestPending,
    mountedRef,
    setCompleted,
    services,
    updateCredentials,
  } = model

  function startBaseURLTest(): void {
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

  async function selectGroup(value: string): Promise<void> {
    if (payloadLocked) return
    setErrorKey('')
    if (value === selectorPlaceholder) {
      await unsavedChanges.runWithoutPrompt(() =>
        navigate({
          to: pagePath('import'),
          search: serializeImportRouteQuery({ mode: 'existing', discoveryFilter: 'unadded' }),
        }),
      )
      return
    }
    const id = parsePositiveRouteInteger(value)
    if (id === undefined) return
    await unsavedChanges.runWithoutPrompt(() =>
      navigate({
        to: pagePath('import'),
        search: serializeImportRouteQuery({
          mode: 'existing',
          groupID: id,
          discoveryFilter: 'unadded',
        }),
      }),
    )
  }

  async function executeImportOperation(): Promise<void> {
    const current = operation.getSnapshot().operation
    if (!current) return
    setErrorKey('')
    setCredentialsSnapshot((current) => ({ ...current, validation: null }))
    const outcome = await operation.execute(async (stableOperation, signal) => {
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
    if (!outcome) return
    if (outcome.kind === 'confirmed') {
      const targetID = current.payload.groupID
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
      await unsavedChanges.runWithoutPrompt(() =>
        navigate({ to: `${pagePath('groups')}/${targetID}` }),
      )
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

  async function submit(): Promise<void> {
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
    await executeImportOperation()
  }

  async function abandonOperation(): Promise<void> {
    if (pending || !payloadLocked) return
    if (!(await unsavedChanges.confirmDiscard()) || pending) return
    operation.reset()
    setCredentialsSnapshot((current) => ({ ...current, validation: null }))
    setErrorKey('')
  }

  return { startBaseURLTest, selectGroup, executeImportOperation, submit, abandonOperation }
}

export type ExistingGroupImportActions = ReturnType<typeof useExistingGroupImportActions>
