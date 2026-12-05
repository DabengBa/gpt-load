import type {
  ModelRouteScheduleDetailDto,
  ModelRouteScheduleDetailRequest,
  ModelRouteScheduleIndexDto,
  ModelRouteSchedulePatchRequest,
  ModelRouteSchedulePatchResponse,
  ModelRouteScheduleRecoverRequest,
  ModelRouteScheduleRecoverResponse,
} from './types'
import type { ApiClient } from '@shared/http/client'
import type { QueryFunctionContext } from '@tanstack/query-core'
import {
  projectModelRouteScheduleDetail,
  projectModelRouteScheduleIndex,
  projectPatchResponse,
  projectRecoverResponse,
} from './projection'
import { controlQueryKeys } from '@shared/control/query-keys'
import { ApiError, InvalidResponseError } from '@shared/http/errors'
import { modelRouteScheduleRevisionConflictCode } from './types'

export function detailPath(request: ModelRouteScheduleDetailRequest): `/api/${string}` {
  const params = new URLSearchParams({
    protocol: request.protocol,
    external_model: request.external_model,
  })
  if (request.operation !== undefined) params.set('operation', request.operation)
  return `/api/model-route/schedule/detail?${params.toString()}`
}

export async function getModelRouteScheduleIndex(
  client: ApiClient,
  signal?: AbortSignal,
): Promise<ModelRouteScheduleIndexDto> {
  return projectModelRouteScheduleIndex(
    await client.request('/api/model-route/schedule', { method: 'GET', signal }),
  )
}

export async function getModelRouteScheduleDetail(
  client: ApiClient,
  request: ModelRouteScheduleDetailRequest,
  signal?: AbortSignal,
): Promise<ModelRouteScheduleDetailDto> {
  return projectModelRouteScheduleDetail(
    await client.request(detailPath(request), { method: 'GET', signal }),
  )
}

export async function updateModelRouteSchedule(
  client: ApiClient,
  body: ModelRouteSchedulePatchRequest,
  signal?: AbortSignal,
): Promise<ModelRouteSchedulePatchResponse> {
  return projectPatchResponse(
    await client.request('/api/model-route/schedule', { method: 'PATCH', json: body, signal }),
  )
}

export async function recoverModelRouteScheduleEntry(
  client: ApiClient,
  body: ModelRouteScheduleRecoverRequest,
  signal?: AbortSignal,
): Promise<ModelRouteScheduleRecoverResponse> {
  return projectRecoverResponse(
    await client.request('/api/model-route/schedule/recover', {
      method: 'POST',
      json: body,
      signal,
    }),
  )
}

export function modelRouteScheduleIndexQueryOptions(client: ApiClient) {
  return {
    queryKey: controlQueryKeys.modelRouteSchedule.index(),
    queryFn: ({ signal }: QueryFunctionContext) => getModelRouteScheduleIndex(client, signal),
  }
}

export function modelRouteScheduleDetailQueryOptions(
  client: ApiClient,
  request: ModelRouteScheduleDetailRequest | undefined,
) {
  return {
    queryKey:
      request === undefined
        ? controlQueryKeys.modelRouteSchedule.details()
        : controlQueryKeys.modelRouteSchedule.detail(request),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const context = request
      if (context === undefined) throw new InvalidResponseError()
      return getModelRouteScheduleDetail(client, context, signal)
    },
    enabled: request !== undefined,
  }
}

export function isModelRouteScheduleRevisionConflict(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status === 409 &&
    error.code === modelRouteScheduleRevisionConflictCode
  )
}
