import type { ApiClient } from '@shared/http/client'
import { RequestCancelledError } from '@shared/http/errors'
import { discoverModels } from '@shared/control/resources/groups'
import type {
  ModelDiscoveryBaseURLSuggestion,
  ModelDiscoveryRequest,
} from '@shared/control/resources/groups'

export interface BaseURLTestControls {
  isCurrent: (identity: number, controller: AbortController) => boolean
  clearController: (controller: AbortController) => void
  setSuggestion: (suggestion: ModelDiscoveryBaseURLSuggestion | null) => void
  setStatus: (status: 'success' | 'error' | null) => void
  setPending: (pending: boolean) => void
}

export interface BaseURLTestState {
  signature: string
  pending: boolean
  suggestion: ModelDiscoveryBaseURLSuggestion | null
  status: 'success' | 'error' | null
}

export function beginBaseURLTest(signature: string): BaseURLTestState {
  return { signature, pending: true, suggestion: null, status: null }
}

export function clearBaseURLTest(signature: string): BaseURLTestState {
  return { signature, pending: false, suggestion: null, status: null }
}

export async function runExistingGroupBaseURLTest(
  apiClient: ApiClient,
  request: ModelDiscoveryRequest,
  controller: AbortController,
  identity: number,
  controls: BaseURLTestControls,
): Promise<void> {
  try {
    const result = await discoverModels(apiClient, request, controller.signal)
    if (!controls.isCurrent(identity, controller)) return
    controls.setSuggestion(result.base_url_suggestion ?? null)
    controls.setStatus(result.base_url_suggestion ? null : 'success')
  } catch (cause: unknown) {
    if (cause instanceof RequestCancelledError || !controls.isCurrent(identity, controller)) return
    controls.setStatus('error')
  } finally {
    if (controls.isCurrent(identity, controller)) {
      controls.clearController(controller)
      controls.setPending(false)
      controls.setStatus(null)
    }
  }
}
