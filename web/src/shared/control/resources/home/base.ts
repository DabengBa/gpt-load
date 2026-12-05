import type { HomeBaseDto } from './types'
import { InvalidResponseError } from '@shared/http/errors'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectEnum,
  projectEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import { knownAccessProtocols } from '@shared/control/protocols'
import { projectAccessKeyCollectionItem } from '../access-keys'

export const homeBaseFields = [
  'server_now_ms',
  'started_at_ms',
  'version',
  'inventory',
  'access_keys',
  'current_access_key',
] as const
export const inventoryFields = [
  'group_count',
  'credential_count',
  'available_credential_count',
  'model_count',
] as const
export const accessKeyFields = ['id', 'name', 'masked_key', 'protocols'] as const
export const statisticsFields = [
  'range',
  'granularity',
  'from_ms',
  'to_ms',
  'observed_at_ms',
  'summary',
  'series',
  'rankings',
] as const
export const summaryFields = [
  'request_count',
  'success_count',
  'failure_count',
  'total_tokens',
  'input_tokens',
  'cache_read_tokens',
  'cache_write_unknown_tokens',
  'estimated_cost_nano_usd',
  'usage_missing_count',
  'partial_count',
  'unpriced_request_count',
  'pricing_partial_count',
] as const
export const trendPointFields = [
  'bucket_start_ms',
  'bucket_end_ms',
  'request_count',
  'failure_count',
] as const
export const rankingsFields = ['models', 'groups', 'access_keys'] as const
export const statisticsRefFields = ['id', 'name', 'deleted'] as const
export const rankingMetricFields = [
  'request_count',
  'total_tokens',
  'estimated_cost_nano_usd',
] as const
export const modelRankingFields = ['model', ...rankingMetricFields] as const
export const groupRankingFields = ['group', ...rankingMetricFields] as const
export const accessKeyRankingFields = ['access_key', ...rankingMetricFields] as const
export const hourMilliseconds = 3_600_000
export const dayMilliseconds = 86_400_000
export const rankingLimit = 5
export const textEncoder = new TextEncoder()

export function invalidResponse(): never {
  throw new InvalidResponseError()
}

export function projectNonBlankTrimmedString(value: unknown): string {
  const result = projectString(value)
  if (result !== result.trim() || result.length === 0) invalidResponse()
  return result
}

export function projectHomeInventory(value: unknown): HomeBaseDto['inventory'] {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, inventoryFields)
  const result = {
    group_count: projectSafeInteger(record.group_count, { minimum: 0 }),
    credential_count: projectSafeInteger(record.credential_count, { minimum: 0 }),
    available_credential_count: projectSafeInteger(record.available_credential_count, {
      minimum: 0,
    }),
    model_count: projectSafeInteger(record.model_count, { minimum: 0 }),
  }
  if (result.available_credential_count > result.credential_count) invalidResponse()
  return result
}

export function projectHomeAccessKey(value: unknown): HomeBaseDto['access_keys'][number] {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, accessKeyFields)
  const maskedKey = projectString(record.masked_key)
  const protocols = projectArray(record.protocols, (protocol) =>
    projectEnum(protocol, knownAccessProtocols),
  )
  if (new Set(protocols).size !== protocols.length) invalidResponse()
  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    name: projectNonBlankTrimmedString(record.name),
    masked_key: maskedKey,
    protocols,
  }
}

export function projectHomeBase(value: unknown): HomeBaseDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, homeBaseFields)
  const serverNowMS = projectEpochMilliseconds(record.server_now_ms)
  const startedAtMS = projectEpochMilliseconds(record.started_at_ms)
  if (startedAtMS > serverNowMS) invalidResponse()
  const accessKeys = projectArray(record.access_keys, projectHomeAccessKey)
  let previousID = 0
  for (const accessKey of accessKeys) {
    if (accessKey.id <= previousID) invalidResponse()
    previousID = accessKey.id
  }
  return {
    server_now_ms: serverNowMS,
    started_at_ms: startedAtMS,
    version: projectNonBlankTrimmedString(record.version),
    inventory: projectHomeInventory(record.inventory),
    access_keys: accessKeys,
    current_access_key:
      record.current_access_key === null
        ? null
        : projectAccessKeyCollectionItem(record.current_access_key),
  }
}
