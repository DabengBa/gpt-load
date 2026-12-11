import { useEffect, useImperativeHandle } from 'react'
import type { Ref } from 'react'

import {
  normalizedModels,
  type ModelDraftItem,
  type ModelSyncMode,
} from '@shared/domain/groups/models/model-diff'
import type { GroupEditorState, GroupModelsEditorHandle } from '../editor-handles'

import { manualRow } from './group-models-tab-helpers'
import { useGroupModelEditorReport } from './use-group-model-editor-report'
import { useGroupModelsTabSave } from './use-group-models-tab-save'
import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'
import type { useGroupModelsTabDiscovery } from './use-group-models-tab-discovery'
type EditorContext = ReturnType<typeof useGroupModelsTabEditorState>
type DiscoveryContext = ReturnType<typeof useGroupModelsTabDiscovery>
type OnStateChange = (state: GroupEditorState) => void
type UseGroupModelsTabActionsArgs = {
  ref?: Ref<GroupModelsEditorHandle>
  actions: EditorContext
  discovery: DiscoveryContext
  onStateChange: OnStateChange
}

export function useGroupModelsTabActions({
  ref,
  actions,
  discovery,
  onStateChange,
}: UseGroupModelsTabActionsArgs) {
  const save = useGroupModelsTabSave(actions, discovery)
  const {
    saved,
    draft,
    canSave,
    dirty,
    recovery,
    setDraft,
    setServerConflicts,
    setEmptyConfirmOpen,
    savedFeedback,
    modelEditorRef,
    emptyCombinedActionRef,
    combinedRecoveryRef,
    setSaveError,
    setSyncDialogOpen,
    stateRef,
    controllerRef,
    operationBlocked,
    saveBarError,
    invalidRowCount,
    pending,
    syncDisabled,
    nextKeyRef,
    recoveryOperationRef,
  } = actions

  async function focusFirstInvalid(): Promise<void> {
    await modelEditorRef.current?.focusFirstInvalid()
  }

  const onFocusFirstInvalid = focusFirstInvalid

  function onEmptyConfirmOpenChange(open: boolean): void {
    setEmptyConfirmOpen(open)
    if (!open) emptyCombinedActionRef.current = null
  }

  function onEmptyConfirmAction(): void {
    const combined = emptyCombinedActionRef.current
    emptyCombinedActionRef.current = null
    if (combined) {
      setEmptyConfirmOpen(false)
      combined()
    } else void save.save()
  }

  function updateModels(models: ModelDraftItem[]): void {
    if (stateRef.current.operationBlocked) return
    setServerConflicts([])
    setSaveError('')
    setDraft((current) => {
      const previousByKey = new Map(current.map((item) => [item.key, item] as const))
      return models.map((item) => {
        const previous = previousByKey.get(item.key)
        return {
          ...item,
          pricing_status:
            previous && previous.id === item.id ? item.pricing_status : pricingStatusForID(item.id),
          name: previous && previous.id === item.id ? item.name : item.id,
          sources: previous && previous.id === item.id ? [...item.sources] : [],
        }
      })
    })
  }

  function pricingStatusForID(id: string): ModelDraftItem['pricing_status'] {
    return actions.knownPricingStatusByID.get(id.trim()) ?? 'pending'
  }

  function createManualRow(): ModelDraftItem {
    return manualRow(nextKeyRef.current++)
  }

  function addManual(): void {
    void modelEditorRef.current?.addManual()
  }

  function setSyncModeValue(mode: ModelSyncMode): void {
    actions.setSyncMode(mode)
    actions.setSyncError('')
  }

  function setSyncDialogOpenValue(open: boolean): void {
    if (!open && pending === 'sync') return
    setSyncDialogOpen(open)
    if (!open) actions.setSyncError('')
  }

  function requestSync(): void {
    if (syncDisabled) return
    actions.setSyncMode('full')
    actions.setSyncError('')
    setSyncDialogOpen(true)
  }

  useImperativeHandle(ref, () => ({
    requestSave: save.requestSave,
    discard: save.discard,
    focusFirstInvalid,
    prepareCombined: () =>
      canSave && (recovery === null || recovery === 'ready') && !stateRef.current.operationBlocked
        ? normalizedModels(draft, saved)
        : undefined,
    acceptCombined: save.acceptCombined,
    recoverCombined: async () => {
      combinedRecoveryRef.current = true
      recoveryOperationRef.current = 'save'
      await save.refreshAfterUncertainWrite()
    },
    confirmCombinedEmpty: (action) => {
      emptyCombinedActionRef.current = action
      setEmptyConfirmOpen(true)
    },
  }))

  useGroupModelEditorReport(onStateChange, {
    dirty,
    pending: operationBlocked,
    error: saveBarError,
    saved: savedFeedback,
    invalid: recovery !== null && recovery !== 'ready',
    invalidRowCount,
  })

  useEffect(
    () => () => {
      controllerRef.current?.abort()
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  return {
    updateModels,
    createManualRow,
    addManual,
    setSyncModeValue,
    setSyncDialogOpenValue,
    requestSync,
    refreshAfterUncertainWrite: save.refreshAfterUncertainWrite,
    confirmSync: save.confirmSync,
    requestSave: save.requestSave,
    save: save.save,
    discard: save.discard,
    onEmptyConfirmOpenChange,
    onEmptyConfirmAction,
    onFocusFirstInvalid,
  }
}
