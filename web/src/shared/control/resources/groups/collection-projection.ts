import type {
  GroupCollectionItemDto,
  GroupCollectionPaginationDto,
  GroupCollectionResponseDto,
  GroupCollectionStatus,
  GroupCollectionSummaryDto,
  GroupOptionDto,
} from '@shared/control/types'
import type {
  CredentialImportResult,
  GroupCopyResult,
  GroupCreateResult,
  GroupInUseData,
  ModelDiscoveryBaseURLSuggestion,
  ModelDiscoveryResult,
  SameTargetConflictData,
} from './contracts'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectEpochMilliseconds,
  projectHTTPURL,
  projectRecord,
  projectSafeInteger,
} from '../projector'
import {
  groupCollectionFields,
  groupCollectionItemFields,
  groupCollectionPaginationFields,
  groupCollectionStatuses,
  groupCollectionSummaryFields,
  groupOptionFields,
} from './contracts'
import { InvalidResponseError } from '@shared/http/errors'
import { projectGroupSiteInfo } from './group-projection'
import {
  projectChannelParams,
  projectNonBlankString,
  projectNullableHTTPURL,
} from './config-projection'
import { projectChannelID } from '@shared/control/resources/channels'
import { projectModelCandidate } from '@shared/control/resources/providers'

export function projectGroupCollectionSummary(value: unknown): GroupCollectionSummaryDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupCollectionSummaryFields)
  const result = {
    total: projectSafeInteger(record.total, { minimum: 0 }),
    available: projectSafeInteger(record.available, { minimum: 0 }),
    unavailable: projectSafeInteger(record.unavailable, { minimum: 0 }),
    disabled: projectSafeInteger(record.disabled, { minimum: 0 }),
  }
  if (result.total !== result.available + result.unavailable + result.disabled) {
    throw new InvalidResponseError()
  }
  return result
}

export function projectGroupCollectionItem(value: unknown): GroupCollectionItemDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupCollectionItemFields)
  const status = projectEnum(record.status, groupCollectionStatuses) as GroupCollectionStatus
  const credentialConfigured = projectBoolean(record.credential_configured)
  const credentialStatus =
    record.credential_status === null
      ? null
      : projectEnum(record.credential_status, [
          'available',
          'cooldown',
          'blacklisted',
          'disabled',
        ] as const)
  if (credentialConfigured !== (credentialStatus !== null)) throw new InvalidResponseError()
  const modelCount = projectSafeInteger(record.model_count, { minimum: 0 })
  const siteInfo = record.site_info === null ? null : projectGroupSiteInfo(record.site_info)

  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    name: projectNonBlankString(record.name),
    channel_id: projectChannelID(record.channel_id),
    params: projectChannelParams(record.params),
    provider_url: projectNullableHTTPURL(record.provider_url),
    status,

    model_count: modelCount,
    client_model_count: projectSafeInteger(record.client_model_count, { minimum: 0 }),
    credential_configured: credentialConfigured,
    credential_status: credentialStatus,
    site_info: siteInfo,
  }
}

export function projectGroupCollectionPagination(value: unknown): GroupCollectionPaginationDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupCollectionPaginationFields)
  return {
    page: projectSafeInteger(record.page, { minimum: 1 }),
    page_size: projectSafeInteger(record.page_size, { minimum: 100, maximum: 100 }) as 100,
    total_items: projectSafeInteger(record.total_items, { minimum: 0 }),
    total_pages: projectSafeInteger(record.total_pages, { minimum: 0 }),
  }
}

export function expectedGroupCollectionTotalPages(totalItems: number, pageSize: number): number {
  if (totalItems === 0) return 0
  const completePages = Math.floor(totalItems / pageSize)
  return completePages + (totalItems % pageSize === 0 ? 0 : 1)
}

export function expectedGroupCollectionPageItems(pagination: GroupCollectionPaginationDto): number {
  if (pagination.total_items === 0 || pagination.page > pagination.total_pages) return 0
  if (pagination.page < pagination.total_pages) return pagination.page_size
  const finalPageItems = pagination.total_items % pagination.page_size
  return finalPageItems === 0 ? pagination.page_size : finalPageItems
}

export function projectGroupCollection(value: unknown): GroupCollectionResponseDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupCollectionFields)
  const items = projectArray(record.items, projectGroupCollectionItem)
  const summary = projectGroupCollectionSummary(record.summary)
  const pagination = projectGroupCollectionPagination(record.pagination)
  if (
    pagination.total_items > summary.total ||
    pagination.total_pages !==
      expectedGroupCollectionTotalPages(pagination.total_items, pagination.page_size) ||
    items.length !== expectedGroupCollectionPageItems(pagination) ||
    new Set(items.map(({ id }) => id)).size !== items.length
  ) {
    throw new InvalidResponseError()
  }
  return {
    observed_at_ms: projectEpochMilliseconds(record.observed_at_ms),
    summary,
    items,
    pagination,
  }
}

export function projectGroupOption(value: unknown): GroupOptionDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupOptionFields)
  const models = projectArray(record.models, projectNonBlankString)
  if (new Set(models).size !== models.length) throw new InvalidResponseError()
  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    name: projectNonBlankString(record.name),
    channel_id: projectChannelID(record.channel_id),
    params: projectChannelParams(record.params),
    provider_url: projectNullableHTTPURL(record.provider_url),
    enabled: projectBoolean(record.enabled),
    models,
  }
}

export function projectGroupOptions(value: unknown): GroupOptionDto[] {
  const options = projectArray(value, projectGroupOption)
  if (new Set(options.map(({ id }) => id)).size !== options.length) {
    throw new InvalidResponseError()
  }
  return options
}

export function projectDiscoveryResult(value: unknown): ModelDiscoveryResult {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['models', 'base_url_suggestion'])
  const models = projectArray(record.models, projectModelCandidate)
  if (new Set(models.map(({ id }) => id)).size !== models.length) throw new InvalidResponseError()
  const suggestion = record.base_url_suggestion
  if (suggestion === undefined) return { models }
  return { models, base_url_suggestion: projectModelDiscoveryBaseURLSuggestion(suggestion) }
}

export function projectModelDiscoveryBaseURLSuggestion(
  value: unknown,
): ModelDiscoveryBaseURLSuggestion {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['base_url', 'status_code'])
  return {
    base_url: projectHTTPURL(record.base_url),
    status_code: projectSafeInteger(record.status_code, { minimum: 100, maximum: 599 }),
  }
}

export function projectGroupCreateResult(value: unknown): GroupCreateResult {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['group_id', 'group_name', 'credential_id'])
  return {
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    group_name: projectNonBlankString(record.group_name),
    credential_id: projectSafeInteger(record.credential_id, { minimum: 1 }),
  }
}

export function projectGroupCopyResult(value: unknown): GroupCopyResult {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['group_id', 'group_name', 'credential_id'])
  return {
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    group_name: projectNonBlankString(record.group_name),
    credential_id:
      record.credential_id === null
        ? null
        : projectSafeInteger(record.credential_id, { minimum: 1 }),
  }
}

export function projectCredentialImportResult(value: unknown): CredentialImportResult {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['group_id', 'credential_id'])
  return {
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    credential_id: projectSafeInteger(record.credential_id, { minimum: 1 }),
  }
}

export function projectIDName(value: unknown): { id: number; name: string } {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['id', 'name'])
  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    name: projectNonBlankString(record.name),
  }
}

export function isSameTargetConflictData(value: unknown): value is SameTargetConflictData {
  try {
    const record = projectRecord(value)
    const groups = projectArray(record.groups, projectIDName)
    return groups.length > 0
  } catch {
    return false
  }
}

export function isGroupInUseData(value: unknown): value is GroupInUseData {
  try {
    const record = projectRecord(value)
    const accessKeys = projectArray(record.access_keys, projectIDName)
    return accessKeys.length > 0
  } catch {
    return false
  }
}
