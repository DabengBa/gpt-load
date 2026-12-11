import type { ModelCandidate } from '@shared/control/resources/providers'
import { appendSelectedCandidates } from '@shared/domain/models/model-draft'

import { useGroupModelRoute } from './use-group-model-route'
import { useGroupModelsTabDiscoveryEffects } from './use-group-models-tab-discovery-effects'
import { useGroupModelsTabDiscoveryRun } from './use-group-models-tab-discovery-run'
import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'

type EditorContext = ReturnType<typeof useGroupModelsTabEditorState>

export function useGroupModelsTabDiscovery(ctx: EditorContext) {
  const {
    groupId,
    supportsModelDiscovery,
    routeState,
    setDiscoveryReady,
    setDiscoveryError,
    setCandidates,
    setDraft,
    setSaveError,
    setServerConflicts,
    stateRef,
    nextKeyRef,
  } = ctx

  const runDiscovery = useGroupModelsTabDiscoveryRun(ctx)

  useGroupModelsTabDiscoveryEffects(ctx, runDiscovery)

  const { setDiscoverySearch, setDiscoveryFilter, setDiscoveryOpen } = useGroupModelRoute(
    groupId,
    routeState,
    stateRef,
  )

  function requestDiscovery(): void {
    if (!supportsModelDiscovery || stateRef.current.operationBlocked) return
    setCandidates([])
    setDiscoveryReady(false)
    setDiscoveryError('')
    const drawerOpen = routeState.discoveryOpen
    if (drawerOpen) void runDiscovery()
    else setDiscoveryOpen(true)
  }

  function confirmCandidates(selectedCandidates: ModelCandidate[]): void {
    if (stateRef.current.operationBlocked) return
    setDraft((current) =>
      appendSelectedCandidates(current, selectedCandidates, (candidate) => ({
        id: candidate.id,
        editable_id: true,
        name: candidate.name,
        sources: [...candidate.sources],
        alias: '',
        alias_enabled: false,
        weight: null,
        priority: null,
        pricing_status: candidate.pricing_status,
        key: nextKeyRef.current++,
      })),
    )
    setServerConflicts([])
    setSaveError('')
    setDiscoveryOpen(false)
  }

  return {
    runDiscovery,
    requestDiscovery,
    confirmCandidates,
    setDiscoverySearch,
    setDiscoveryFilter,
    setDiscoveryOpen,
  }
}
