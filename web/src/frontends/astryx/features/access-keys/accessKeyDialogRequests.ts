import {
  deleteAccessKey,
  resetAccessKeyCostLimits,
  rotateAccessKey,
} from '@shared/control/resources/access-keys'
import type { AccessKeyRotateResultDto } from '@shared/control/types'

type ApiClient = Parameters<typeof deleteAccessKey>[0]

export interface RotateRequestOptions {
  apiClient: ApiClient
  id: number
  operationID: string
  signal: AbortSignal
}

export function submitCostLimitReset(
  apiClient: ApiClient,
  id: number,
  ruleIDs: number[],
  signal: AbortSignal,
): Promise<void> {
  return resetAccessKeyCostLimits(apiClient, id, ruleIDs, signal)
}

export function submitDelete(apiClient: ApiClient, id: number, signal: AbortSignal): Promise<void> {
  return deleteAccessKey(apiClient, id, signal)
}

export function requestRotation(options: RotateRequestOptions): Promise<AccessKeyRotateResultDto> {
  return rotateAccessKey(options.apiClient, options.id, options.operationID, options.signal)
}
