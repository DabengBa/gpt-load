import type { MutableRefObject } from 'react'

import type { ApiClientWithResponse } from '@shared/http/client'
import type { ModelCandidate } from '@shared/control/resources/providers'
import {
  discoverModels,
  type ModelDiscoveryBaseURLSuggestion,
  type ModelDiscoveryRequest,
} from '@shared/control/resources/groups'
import { RequestCancelledError } from '@shared/http/errors'
import { mergeCandidateMetadata, appendSelectedCandidates } from '@shared/domain/models/model-draft'
import { createDiscoveredModelDraft } from '@shared/domain/import/model-draft'
import type { ImportDraft, ModelDraftItem } from '@shared/domain/import/model-draft'


export interface DiscoveryRefs {
  controller: MutableRefObject<AbortController | undefined>
  requestIdentity: MutableRefObject<number>
  panelRun: MutableRefObject<boolean>
  rediscoverBaseURL: MutableRefObject<string | null>
}

export function buildDiscoveryRequest(
  draft: ImportDraft,
  proxyOverride: Extract<ModelDiscoveryRequest, { channel_id: string }>['proxy'],
): ModelDiscoveryRequest {
  return {
    channel_id: draft.channel_id,
    params: Object.fromEntries(
      Object.entries(draft.params).map(([key, value]) => [key, value.trim()]),
    ),
    ...(proxyOverride === undefined ? {} : { proxy: proxyOverride }),
    credentials: draft.credentials,
  }
}

export async function runDiscoveryRequest(options: {
  apiClient: ApiClientWithResponse
  request: ModelDiscoveryRequest
  controller: AbortController
  identity: number
  refs: DiscoveryRefs
  isCurrent: (identity: number, controller: AbortController) => boolean
  onSuccess: (result: {
    models: ModelCandidate[]
    base_url_suggestion?: ModelDiscoveryBaseURLSuggestion | null
  }) => void
  onFinished: () => void
  onError: () => void
  onDraftModels: (updater: (current: ImportDraft) => ImportDraft) => void
}): Promise<void> {
  const {
    apiClient,
    request,
    controller,
    identity,
    refs,
    isCurrent,
    onSuccess,
    onFinished,
    onError,
    onDraftModels,
  } = options
  try {
    const result = await discoverModels(apiClient, request, controller.signal)
    if (!isCurrent(identity, controller)) return
    onSuccess(result)
    if (result.base_url_suggestion) return
    onDraftModels((current) => ({
      ...current,
      models: mergeCandidateMetadata(current.models, result.models),
    }))
  } catch (cause: unknown) {
    if (cause instanceof RequestCancelledError || !isCurrent(identity, controller)) {
      return
    }
    onError()
  } finally {
    if (isCurrent(identity, controller)) {
      refs.controller.current = undefined
      onFinished()
    }
  }
}

export function appendDiscoveredModels(
  current: ImportDraft,
  selectedCandidates: ModelCandidate[],
  nextKey: () => number,
): ImportDraft {
  return {
    ...current,
    models: appendSelectedCandidates(current.models, selectedCandidates, (candidate) =>
      createDiscoveredModelDraft([candidate], nextKey).at(0)!,
    ),
  }
}


export function updateModelRows(current: ImportDraft, models: ModelDraftItem[]): ImportDraft {
  const previousByKey = new Map(current.models.map((item) => [item.key, item] as const))
  return {
    ...current,
    models: models.map((item) => {
      const previous = previousByKey.get(item.key)
      return previous && previous.id === item.id
        ? { ...item, sources: [...item.sources] }
        : { ...item, name: item.id, sources: [], pricing_status: 'pending' }
    }),
  }
}
