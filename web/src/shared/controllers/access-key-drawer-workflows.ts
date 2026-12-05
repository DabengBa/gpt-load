import { RequestCancelledError } from '@shared/http/errors'
import type { AccessKeyDto } from '@shared/control/types'
import type { CreateAccessKeyRequest } from '@shared/control/resources/access-keys'
import { createAccessKey, updateAccessKey } from '@shared/control/resources/access-keys'
import { applyInvalidationPlan, mutationInvalidationPlans } from '@shared/control/invalidation'
import { classifyMutationOutcome } from '@shared/control/mutation-outcome'
import {
  accessKeyMatchesUpdatePatch,
  buildAccessKeyUpdatePatch,
  buildCreateAccessKeyInput,
  createAccessKeyDraft,
  isAccessKeyDraftDirty,
} from '@shared/domain/access-keys/access-key-patch'
import { cloneAccessKeyCreatePayload } from '@shared/domain/access-keys/access-key-create-operation'
import {
  findAccessKeyForReconciliation,
  type PendingAccessKeyEditOperation,
} from '@shared/domain/access-keys/access-key-edit-operation'
import {
  isAccessKeyDrawerCreateOperationActive,
  type AccessKeyDrawerCore,
} from './access-key-drawer-core'

function markMutationOutcome(
  core: AccessKeyDrawerCore,
  outcome: ReturnType<typeof classifyMutationOutcome>,
  currentBase: AccessKeyDto | null,
  updateBody: ReturnType<typeof buildAccessKeyUpdatePatch> | null,
  activeCreatePayload: CreateAccessKeyRequest | null,
  activeOperationID: string,
): void {
  const { ops, patchState } = core
  patchState({ failed: outcome.kind === 'failed' })
  if (!currentBase && outcome.kind === 'failed' && outcome.reason === 'rejected') {
    patchState({
      operationID: ops.generateOperationID(),
      createPayload: null,
      createOperationRetained: false,
    })
    ops.setCreateOperation(null)
  } else if (
    !currentBase &&
    activeCreatePayload &&
    (outcome.kind === 'indeterminate' || outcome.kind === 'reconciling')
  ) {
    ops.setCreateOperation({
      idempotencyKey: activeOperationID,
      payload: cloneAccessKeyCreatePayload(activeCreatePayload),
      state: outcome.kind,
    })
    patchState({ createOperationRetained: true })
  } else if (
    currentBase &&
    updateBody &&
    (outcome.kind === 'indeterminate' || outcome.kind === 'reconciling')
  ) {
    const operation: PendingAccessKeyEditOperation = {
      base: currentBase,
      patch: updateBody,
      state: outcome.kind,
    }
    patchState({ editReconciliation: operation, editOperationRetained: true })
    ops.setEditOperation(operation)
  }
  patchState({
    mutationState:
      outcome.kind === 'reconciling'
        ? 'reconciling'
        : outcome.kind === 'indeterminate'
          ? 'indeterminate'
          : 'idle',
  })
}

export async function saveAccessKeyDrawer(
  core: AccessKeyDrawerCore,
  valid: boolean,
): Promise<void> {
  const state = core.getState()
  const { ops, patchState } = core
  if (state.pending) return
  if (state.editReconciliation) {
    await reconcileAccessKeyDrawerEdit(core)
    return
  }
  const createOperationActive = isAccessKeyDrawerCreateOperationActive(state)
  if (!createOperationActive && !(valid && isAccessKeyDraftDirty(state.draft, state.base))) {
    return
  }
  const currentBase = state.base
  const updateBody = currentBase ? buildAccessKeyUpdatePatch(currentBase, state.draft) : null
  const activeCreatePayload = currentBase
    ? null
    : (state.createPayload ?? buildCreateAccessKeyInput(state.draft))
  if (updateBody && Object.keys(updateBody).length === 0) return
  if (activeCreatePayload && !state.createPayload) {
    state.createPayload = cloneAccessKeyCreatePayload(activeCreatePayload)
  }
  patchState({ pending: true, failed: false, editNotApplied: false, mutationState: 'idle' })
  core.getController()?.abort()
  const activeController = new AbortController()
  core.setController(activeController)
  const activeOperationID = core.getState().operationID
  let savedName = ''
  let savedKind: 'created' | 'updated' | null = null
  let createdAccessKey: AccessKeyDto | null = null
  const stale = () =>
    core.getController() !== activeController ||
    !ops.isOpen() ||
    core.getState().operationID !== activeOperationID
  try {
    const saved = currentBase
      ? await updateAccessKey(ops.client, currentBase.id, updateBody!, activeController.signal)
      : await createAccessKey(
          ops.client,
          activeCreatePayload!,
          activeOperationID,
          activeController.signal,
        )
    if (stale()) return
    if (currentBase) {
      patchState({
        base: saved,
        draft: createAccessKeyDraft(saved),
        editReconciliation: null,
        editOperationRetained: false,
      })
      ops.setEditOperation(null)
    } else {
      createdAccessKey = saved
      patchState({ createPayload: null, createOperationRetained: false })
      ops.setCreateOperation(null)
    }
    savedName = saved.name
    await applyInvalidationPlan(
      ops.queryClient,
      mutationInvalidationPlans.accessKey[currentBase ? 'update' : 'create'],
    )
    if (createdAccessKey) {
      patchState({
        base: createdAccessKey,
        draft: createAccessKeyDraft(createdAccessKey),
      })
    }
    savedKind = currentBase ? 'updated' : 'created'
  } catch (error: unknown) {
    if (stale()) return
    if (error instanceof RequestCancelledError) return
    const outcome = classifyMutationOutcome({ kind: 'error', error, requestSent: true })
    markMutationOutcome(
      core,
      outcome,
      currentBase,
      updateBody,
      activeCreatePayload,
      activeOperationID,
    )
  } finally {
    if (core.getController() === activeController) {
      core.setController(null)
      patchState({ pending: false })
    }
  }
  if (savedKind) ops.onSaved(savedKind, savedName)
}

function applyReconciledAccessKeyState(
  core: AccessKeyDrawerCore,
  attempt: PendingAccessKeyEditOperation,
  latest: AccessKeyDto | null | undefined,
): { confirmedName: string | null; shouldFinish: boolean } {
  const { ops, patchState } = core
  if (!latest) {
    patchState({
      editReconciliation: null,
      editOperationRetained: false,
      mutationState: 'idle',
      failed: true,
    })
    ops.setEditOperation(null)
    return { confirmedName: null, shouldFinish: true }
  }
  if (accessKeyMatchesUpdatePatch(latest, attempt.patch, attempt.base)) {
    patchState({
      base: latest,
      draft: createAccessKeyDraft(latest),
      editReconciliation: null,
      editOperationRetained: false,
      mutationState: 'idle',
    })
    ops.setEditOperation(null)
    return { confirmedName: latest.name, shouldFinish: false }
  }
  if (
    Object.keys(buildAccessKeyUpdatePatch(attempt.base, createAccessKeyDraft(latest))).length === 0
  ) {
    patchState({
      base: latest,
      editReconciliation: null,
      editOperationRetained: false,
      mutationState: 'idle',
      failed: true,
      editNotApplied: true,
    })
    ops.setEditOperation(null)
    return { confirmedName: null, shouldFinish: true }
  }
  const operation: PendingAccessKeyEditOperation = { ...attempt, state: 'indeterminate' }
  patchState({ editReconciliation: operation, mutationState: operation.state })
  ops.setEditOperation(operation)
  return { confirmedName: null, shouldFinish: false }
}

export async function reconcileAccessKeyDrawerEdit(core: AccessKeyDrawerCore): Promise<void> {
  const initial = core.getState()
  const attempt = initial.editReconciliation
  const { ops, patchState } = core
  if (!attempt || initial.pending) return
  patchState({ pending: true, failed: false, editNotApplied: false })
  core.getController()?.abort()
  const activeController = new AbortController()
  core.setController(activeController)
  let confirmedName: string | null = null
  const stale = () =>
    core.getController() !== activeController ||
    core.getState().editReconciliation !== attempt ||
    !ops.isOpen()
  try {
    const latest = await findAccessKeyForReconciliation(
      ops.client,
      attempt.base.id,
      activeController.signal,
    )
    if (stale()) return
    await applyInvalidationPlan(
      ops.queryClient,
      mutationInvalidationPlans.accessKey.reconcile,
      () => !stale(),
    )
    if (stale()) return
    const result = applyReconciledAccessKeyState(core, attempt, latest)
    if (result.shouldFinish) return
    if (result.confirmedName) {
      await applyInvalidationPlan(
        ops.queryClient,
        mutationInvalidationPlans.accessKey.reconcileConfirmed,
        () => core.getController() === activeController && ops.isOpen(),
      )
      if (core.getController() === activeController && ops.isOpen()) {
        confirmedName = result.confirmedName
      }
    }
  } catch (error: unknown) {
    if (
      core.getController() === activeController &&
      core.getState().editReconciliation === attempt &&
      !(error instanceof RequestCancelledError)
    ) {
      const operation: PendingAccessKeyEditOperation = { ...attempt, state: 'indeterminate' }
      patchState({ editReconciliation: operation, mutationState: operation.state })
      ops.setEditOperation(operation)
    }
  } finally {
    if (core.getController() === activeController) {
      core.setController(null)
      patchState({ pending: false })
    }
  }
  if (confirmedName && ops.isOpen()) ops.onSaved('updated', confirmedName)
}
