import { ApiError, RequestCancelledError } from '@shared/http/errors'
import {
  cacheGroupModels,
  invalidateGroupModelDependents,
  replaceGroupModelsResource,
  type GroupModelsDto,
} from '@shared/control/resources/groups'
import {
  createModelDraft,
  normalizedModels,
  reconcileUncertainModels,
} from '@shared/domain/groups/models/model-diff'
import { readModelNameConflicts } from '@shared/domain/models/model-draft'

import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'
import type { useGroupModelsTabDiscovery } from './use-group-models-tab-discovery'

type EditorContext = ReturnType<typeof useGroupModelsTabEditorState>
type DiscoveryContext = ReturnType<typeof useGroupModelsTabDiscovery>

function createSaveCoreOps(actions: EditorContext) {
  async function acceptSavedModels(result: GroupModelsDto): Promise<void> {
    await cacheGroupModels(actions.queryClient, actions.groupId, result)
    const next = createModelDraft(result.items).map((item) => ({
      ...item,
      key: actions.nextKeyRef.current++,
    }))
    actions.setSaved(next)
    actions.setDraft(next.map((item) => ({ ...item, sources: [...item.sources] })))
    actions.setServerConflicts([])
    actions.setRecovery(null)
  }

  async function acceptCombined(result: GroupModelsDto): Promise<void> {
    await acceptSavedModels(result)
    await invalidateGroupModelDependents(actions.queryClient, actions.groupId)
    actions.showSavedFeedback()
  }

  function discard(): void {
    if (
      actions.stateRef.current.operationBlocked ||
      (actions.recovery !== null && actions.recovery !== 'ready' && actions.recovery !== 'conflict')
    )
      return
    actions.clearSavedFeedback()
    actions.setServerConflicts([])
    actions.setSaveError('')
    actions.setRecovery(null)
    actions.setDraft(
      actions.stateRef.current.saved.map((item) => ({ ...item, sources: [...item.sources] })),
    )
  }

  return { acceptSavedModels, acceptCombined, discard }
}

function createSyncOps(
  actions: EditorContext,
  setDiscoveryOpen: (open: boolean) => void,
  acceptSavedModels: (result: GroupModelsDto) => Promise<void>,
) {
  async function refreshAfterUncertainWrite(): Promise<void> {
    actions.setRecovery('checking')
    const result = await actions.query.refetch()
    if (result.isError || !result.data) {
      actions.setRecovery('failed')
      return
    }
    const previousByEntry = new Map(
      actions.stateRef.current.saved
        .filter((item) => item.entry_id)
        .map((item) => [item.entry_id, item]),
    )
    const refreshed = createModelDraft(result.data.items).map((item) => ({
      ...item,
      key:
        (item.entry_id && previousByEntry.get(item.entry_id)?.key) || actions.nextKeyRef.current++,
    }))
    const reconciled = reconcileUncertainModels(
      actions.stateRef.current.saved,
      actions.stateRef.current.draft,
      refreshed,
      actions.recoveryOperationRef.current,
    )
    actions.setDraft(reconciled.draft)
    actions.setSaved(reconciled.saved)
    actions.setRecovery(
      reconciled.conflict || actions.combinedRecoveryRef.current ? 'conflict' : 'ready',
    )
    if (actions.recoveryOperationRef.current === 'sync') {
      actions.setDiscoveryReady(false)
      actions.setSyncDialogOpen(false)
      setDiscoveryOpen(false)
    }
    void invalidateGroupModelDependents(actions.queryClient, actions.groupId)
  }

  async function confirmSync(): Promise<void> {
    if (
      actions.stateRef.current.operationBlocked ||
      actions.syncChangeCount === 0 ||
      actions.syncConflicts.length
    )
      return
    const active = new AbortController()
    const models = actions.syncRequestModels
    actions.controllerRef.current = active
    actions.setPending('sync')
    actions.clearSavedFeedback()
    actions.setSyncError('')
    try {
      const result = await replaceGroupModelsResource(
        actions.apiClient,
        actions.groupId,
        { models },
        active.signal,
      )
      if (actions.controllerRef.current !== active || actions.stateRef.current.blocked) return
      await acceptSavedModels(result)
      actions.setDiscoveryReady(false)
      actions.setSyncDialogOpen(false)
      setDiscoveryOpen(false)
      await invalidateGroupModelDependents(actions.queryClient, actions.groupId)
      actions.showSavedFeedback()
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || actions.controllerRef.current !== active) return
      actions.setSyncError(actions.t('group.modelEditor.sync.saveFailed'))
      actions.combinedRecoveryRef.current = false
      actions.recoveryOperationRef.current = 'sync'
      await refreshAfterUncertainWrite()
    } finally {
      if (actions.controllerRef.current === active) {
        actions.controllerRef.current = undefined
        actions.setPending(null)
      }
    }
  }

  return { refreshAfterUncertainWrite, confirmSync }
}

function createSaveRequestOps(
  actions: EditorContext,
  refreshAfterUncertainWrite: () => Promise<void>,
  acceptSavedModels: (result: GroupModelsDto) => Promise<void>,
) {
  function requestSave(): void {
    if (
      actions.stateRef.current.operationBlocked ||
      !actions.canSave ||
      (actions.recovery !== null && actions.recovery !== 'ready')
    )
      return
    if (actions.empty) {
      actions.setEmptyConfirmOpen(true)
      return
    }
    void save()
  }

  async function save(): Promise<void> {
    if (
      actions.stateRef.current.operationBlocked ||
      !actions.canSave ||
      (actions.recovery !== null && actions.recovery !== 'ready')
    )
      return
    const active = new AbortController()
    actions.controllerRef.current = active
    actions.setPending('save')
    actions.clearSavedFeedback()
    actions.setSaveError('')
    let shouldFocusInvalid = false
    try {
      const result = await replaceGroupModelsResource(
        actions.apiClient,
        actions.groupId,
        { models: normalizedModels(actions.draft, actions.saved) },
        active.signal,
      )
      if (actions.controllerRef.current !== active || actions.stateRef.current.blocked) return
      await acceptSavedModels(result)
      actions.setEmptyConfirmOpen(false)
      await invalidateGroupModelDependents(actions.queryClient, actions.groupId)
      actions.showSavedFeedback()
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || actions.controllerRef.current !== active) return
      actions.combinedRecoveryRef.current = false
      actions.recoveryOperationRef.current = 'save'
      await refreshAfterUncertainWrite()
      const nextConflicts =
        cause instanceof ApiError && cause.code === 'MODEL_NAME_CONFLICT'
          ? readModelNameConflicts(cause.data)
          : []
      if (nextConflicts.length) {
        actions.setServerConflicts(nextConflicts)
        shouldFocusInvalid = true
      } else {
        actions.setSaveError(actions.t('group.modelEditor.saveFailed'))
      }
    } finally {
      if (actions.controllerRef.current === active) {
        actions.controllerRef.current = undefined
        actions.setPending(null)
      }
    }
    if (shouldFocusInvalid) {
      await actions.modelEditorRef.current?.focusFirstInvalid()
    }
  }

  return { requestSave, save }
}

function createSaveOperations(actions: EditorContext, setDiscoveryOpen: (open: boolean) => void) {
  const core = createSaveCoreOps(actions)
  const sync = createSyncOps(actions, setDiscoveryOpen, core.acceptSavedModels)
  const request = createSaveRequestOps(
    actions,
    sync.refreshAfterUncertainWrite,
    core.acceptSavedModels,
  )
  return { ...core, ...sync, ...request }
}

export function useGroupModelsTabSave(actions: EditorContext, discovery: DiscoveryContext) {
  const { setDiscoveryOpen } = discovery
  return createSaveOperations(actions, setDiscoveryOpen)
}
