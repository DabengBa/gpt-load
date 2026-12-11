import { useEffect, useRef } from 'react'

import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'

type EditorContext = ReturnType<typeof useGroupModelsTabEditorState>

export function useGroupModelsTabDiscoveryEffects(
  ctx: EditorContext,
  runDiscovery: () => Promise<void>,
) {
  const {
    groupId,
    query,
    routeState,
    supportsModelDiscovery,
    discoveryReady,
    setDiscoveryReady,
    setDiscoveryBaseURLSuggestion,
    setCandidates,
    setSyncDialogOpen,
    setSyncError,
    clearSavedFeedback,
    saved,
    draft,
    pending,
    dirty,
    operationBlocked,
    hydrateModels,
    stateRef,
    controllerRef,
    runDiscoveryRef,
    hydrateModelsRef,
    blocked,
  } = ctx

  // Sync pass — must run before every effect that reads the refs above.
  useEffect(() => {
    stateRef.current = {
      dirty,
      operationBlocked,
      blocked,
      saved,
      draft,
      pending,
    }
    hydrateModelsRef.current = hydrateModels
    runDiscoveryRef.current = runDiscovery
  })

  useEffect(() => {
    hydrateModelsRef.current(query.data)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query.data])

  // Classic watch(props.blocked): unblocking re-runs hydration so edits that
  // arrived while blocked are picked up.
  const wasBlockedRef = useRef(blocked)
  useEffect(() => {
    if (wasBlockedRef.current && !blocked) hydrateModelsRef.current(query.data)
    wasBlockedRef.current = blocked
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [blocked, query.data])

  // Classic watch(dirty): a fresh edit clears the saved flash.
  useEffect(() => {
    if (dirty) clearSavedFeedback()
  }, [dirty, clearSavedFeedback])

  // Classic watch(props.groupId): switching groups drops discovery state.
  const lastGroupIdRef = useRef(groupId)
  useEffect(() => {
    if (lastGroupIdRef.current === groupId) return
    lastGroupIdRef.current = groupId
    setCandidates([])
    setDiscoveryReady(false)
    setDiscoveryBaseURLSuggestion(undefined)
    setSyncDialogOpen(false)
    setSyncError('')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [groupId])

  // Classic watch([discoveryOpen, models, supported]): opening the drawer
  // triggers discovery once; closing aborts an in-flight discover.
  useEffect(() => {
    if (!routeState.discoveryOpen) {
      if (stateRef.current.pending === 'discover') controllerRef.current?.abort()
      return
    }
    if (
      supportsModelDiscovery &&
      query.data &&
      !stateRef.current.operationBlocked &&
      !discoveryReady
    ) {
      void runDiscoveryRef.current()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeState.discoveryOpen, query.data, supportsModelDiscovery, discoveryReady])
}
