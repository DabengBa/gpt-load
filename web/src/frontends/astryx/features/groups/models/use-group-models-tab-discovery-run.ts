import { ApiError, RequestCancelledError } from '@shared/http/errors'
import { discoverGroupModels } from '@shared/control/resources/groups'
import { mergeCandidateMetadata } from '@shared/domain/models/model-draft'

import type { useGroupModelsTabEditorState } from './use-group-models-tab-editor-state'

type EditorContext = ReturnType<typeof useGroupModelsTabEditorState>

export function useGroupModelsTabDiscoveryRun(ctx: EditorContext) {
  const {
    t,
    apiClient,
    groupId,
    supportsModelDiscovery,
    setDiscoveryReady,
    setDiscoveryBaseURLSuggestion,
    setDiscoveryError,
    setPending,
    setCandidates,
    setDraft,
    stateRef,
    controllerRef,
  } = ctx

  return async function runDiscovery(): Promise<void> {
    if (!supportsModelDiscovery || stateRef.current.operationBlocked) return
    controllerRef.current?.abort()
    setDiscoveryReady(false)
    setDiscoveryBaseURLSuggestion(undefined)
    const active = new AbortController()
    controllerRef.current = active
    setPending('discover')
    try {
      const result = await discoverGroupModels(apiClient, groupId, active.signal)
      if (controllerRef.current !== active || stateRef.current.blocked) return
      setCandidates(result.models)
      setDiscoveryBaseURLSuggestion(result.base_url_suggestion)
      if (result.base_url_suggestion) return
      setDraft((current) => mergeCandidateMetadata(current, result.models))
      setDiscoveryReady(true)
    } catch (cause: unknown) {
      if (cause instanceof RequestCancelledError || controllerRef.current !== active) return
      setDiscoveryReady(false)
      setDiscoveryError(
        cause instanceof ApiError && cause.code === 'NO_ACTIVE_CREDENTIAL'
          ? t('group.modelEditor.noActiveCredential.title')
          : t('common.modelDiscoveryFailed'),
      )
    } finally {
      if (controllerRef.current === active) {
        controllerRef.current = undefined
        setPending(null)
      }
    }
  }
}
