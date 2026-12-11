import { useRef, useState } from 'react'

import type { GroupModelsDto } from '@shared/control/resources/groups'
import type { ModelCandidate } from '@shared/control/resources/providers'
import type { ModelAliasEditorLabels } from '@shared/domain/models/model-draft'
import {
  createModelDraft,
  createModelSyncDiff,
  findModelNameConflicts,
  syncedModels,
  type ModelSyncMode,
} from '@shared/domain/groups/models/model-diff'

import type { useT } from '../../../app/i18n'
import { useTransientFlag } from '../../../app/use-transient-flag'
import type { ModelAliasEditorHandle } from '../../models/ModelAliasEditor'
import { useModelUnsavedChanges } from './group-models-tab-helpers'
import { analyzeModelDraft } from './model-editor-analysis'
import { buildAliasEditorLabels } from './model-editor-labels'
import type { useGroupModelsTabData } from './use-group-models-tab-data'

export function useGroupModelsTabEditorState({
  t,
  blocked,
  unified,
  ...ctx
}: ReturnType<typeof useGroupModelsTabData> & {
  t: ReturnType<typeof useT>
  blocked: boolean
  unified: boolean
}) {
  const {
    saved,
    setSaved,
    draft,
    setDraft,
    pending,
    discoveryReady,
    saveError,
    setSaveError,
    recovery,
    serverConflicts,
    setServerConflicts,
  } = ctx

  const modelEditorRef = useRef<ModelAliasEditorHandle>(null)
  const [emptyConfirmOpen, setEmptyConfirmOpen] = useState(false)
  const emptyCombinedActionRef = useRef<(() => void) | null>(null)
  const combinedRecoveryRef = useRef(false)
  const [candidates, setCandidates] = useState<ModelCandidate[]>([])
  const [syncDialogOpen, setSyncDialogOpen] = useState(false)
  const [syncMode, setSyncMode] = useState<ModelSyncMode>('full')
  const [syncError, setSyncError] = useState('')
  const {
    value: savedFeedback,
    clear: clearSavedFeedback,
    show: showSavedFeedback,
  } = useTransientFlag(1_600)
  const nextKeyRef = useRef(1)
  const controllerRef = useRef<AbortController | undefined>(undefined)

  const operationBlocked = pending !== null || blocked
  const analysis = analyzeModelDraft({
    saved,
    draft,
    serverConflicts,
    saveError,
    operationBlocked,
    t,
  })
  const { conflicts, dirty, empty, canSave, saveBarError, invalidRowCount } = analysis
  const savePending = pending === 'save' || pending === 'sync'

  const pendingPricingCount = draft.filter((item) => item.pricing_status === 'pending').length
  const currentModelIDs = draft.map((item) => item.id.trim()).filter(Boolean)
  const knownPricingStatusByID = new Map(
    saved.map((item) => [item.id, item.pricing_status] as const),
  )
  const syncDiff = createModelSyncDiff(saved, candidates)
  const syncRequestModels = syncedModels(saved, syncDiff, syncMode)
  const syncConflicts = findModelNameConflicts(syncRequestModels)
  const syncChangeCount =
    (syncMode === 'cleanup' ? 0 : syncDiff.additions.length) +
    (syncMode === 'add' ? 0 : syncDiff.removals.length)
  const syncDisabled = !discoveryReady || dirty || operationBlocked || recovery !== null
  const syncDisabledReason = dirty ? t('group.modelEditor.sync.dirty') : undefined

  const aliasEditorLabels: ModelAliasEditorLabels = buildAliasEditorLabels(t, pendingPricingCount)

  const unsavedChangesDialog = useModelUnsavedChanges(dirty, operationBlocked, unified)

  // Latest-state refs so the effects below read current values without
  // re-subscribing on every draft keystroke (classic watches fire only on the
  // watched source, while guards read live state). Written in the first
  // passive effect of every commit — react-hooks/refs forbids render writes.
  const stateRef = useRef({
    dirty,
    operationBlocked,
    blocked,
    saved,
    draft,
    pending,
  })

  function hydrateModels(models: GroupModelsDto | undefined): void {
    const { dirty: isDirty, operationBlocked: isBlocked } = stateRef.current
    if (!models || isDirty || isBlocked) return
    const next = createModelDraft(models.items).map((item) => ({
      ...item,
      key: nextKeyRef.current++,
    }))
    setSaved(next)
    setDraft(next.map((item) => ({ ...item, sources: [...item.sources] })))
    setServerConflicts([])
    setSaveError('')
  }
  const hydrateModelsRef = useRef(hydrateModels)
  const runDiscoveryRef = useRef<() => Promise<void>>(async () => {})

  return {
    ...ctx,
    t,
    blocked,
    unified,
    modelEditorRef,
    emptyConfirmOpen,
    setEmptyConfirmOpen,
    emptyCombinedActionRef,
    combinedRecoveryRef,
    candidates,
    setCandidates,
    syncDialogOpen,
    setSyncDialogOpen,
    syncMode,
    setSyncMode,
    syncError,
    setSyncError,
    savedFeedback,
    clearSavedFeedback,
    showSavedFeedback,
    nextKeyRef,
    controllerRef,
    operationBlocked,
    conflicts,
    dirty,
    empty,
    canSave,
    saveBarError,
    invalidRowCount,
    savePending,
    pendingPricingCount,
    currentModelIDs,
    knownPricingStatusByID,
    syncDiff,
    syncRequestModels,
    syncConflicts,
    syncChangeCount,
    syncDisabled,
    syncDisabledReason,
    aliasEditorLabels,
    unsavedChangesDialog,
    stateRef,
    hydrateModels,
    hydrateModelsRef,
    runDiscoveryRef,
  }
}
