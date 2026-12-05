import type {
  EntryCircuitBreakerDto,
  GroupCollectionSiteInfoDto,
  GroupModelItemDto,
  GroupModelsDto,
  GroupSettingsDto,
  GroupSiteAccessDto,
  GroupSiteInfoSnapshotDto,
  GroupSummaryDto,
  GroupUnavailableReason,
} from '@shared/control/types'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectNullableEpochMilliseconds,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import {
  groupCollectionStatuses,
  groupModelItemFields,
  groupModelsFields,
  groupSettingsFields,
  groupSiteAccessFields,
  groupSiteInfoFields,
  groupSiteInfoSnapshotFields,
  groupSiteInfoStatuses,
  groupSummaryFields,
  groupUnavailableReasons,
} from './contracts'
import {
  projectChannelParams,
  projectNonBlankString,
  projectNullableFiniteNumber,
  projectNullableHTTPURL,
  projectRuntimeConfig,
  projectSiteRootURL,
} from './config-projection'
import { InvalidResponseError } from '@shared/http/errors'
import { projectChannelID } from '@shared/control/resources/channels'
import { projectProxyView } from '../proxy'

/** Mirrors `GroupCollectionSiteInfo`: absent credentials surface as `null`, never as a blank object. */
export function projectGroupSiteInfo(value: unknown): GroupCollectionSiteInfoDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupSiteInfoFields)
  return {
    status: projectEnum(record.status, groupSiteInfoStatuses),
    site_root_url: projectSiteRootURL(record.site_root_url),
    site_name: projectString(record.site_name, { allowEmpty: true }),
    remaining_amount: projectNullableFiniteNumber(record.remaining_amount),
    currency_symbol: projectString(record.currency_symbol, { allowEmpty: true }),
    effective_group: projectString(record.effective_group, { allowEmpty: true }),
    group_ratio: projectNullableFiniteNumber(record.group_ratio),
    fetched_at_ms: projectNullableEpochMilliseconds(record.fetched_at_ms),
    last_error: projectString(record.last_error, { allowEmpty: true }),
  }
}

export function projectGroupSiteInfoSnapshot(value: unknown): GroupSiteInfoSnapshotDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupSiteInfoSnapshotFields)
  return {
    ...projectGroupSiteInfo(
      Object.fromEntries(groupSiteInfoFields.map((field) => [field, record[field]] as const)),
    ),
    announcement_count: projectSafeInteger(record.announcement_count, { minimum: 0 }),
  }
}

export function projectGroupSiteAccess(value: unknown): GroupSiteAccessDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupSiteAccessFields)
  const tokenConfigured = projectBoolean(record.token_configured)
  const snapshot = record.snapshot === null ? null : projectGroupSiteInfoSnapshot(record.snapshot)
  // The backend only exposes a snapshot once a token is stored.
  if (tokenConfigured !== (snapshot !== null)) throw new InvalidResponseError()
  return {
    user_id: projectString(record.user_id, { allowEmpty: true }),
    token_configured: tokenConfigured,
    site_root_url: projectSiteRootURL(record.site_root_url),
    snapshot,
  }
}

export function projectGroupSummary(value: unknown): GroupSummaryDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupSummaryFields)
  const serviceStatus = projectEnum(record.service_status, groupCollectionStatuses)
  const serviceStatusReason =
    record.service_status_reason === null
      ? null
      : (projectEnum(
          record.service_status_reason,
          groupUnavailableReasons,
        ) as GroupUnavailableReason)
  if ((serviceStatus === 'unavailable') !== (serviceStatusReason !== null)) {
    throw new InvalidResponseError()
  }
  if (projectBoolean(record.credential_configured) !== (record.credential_status !== null)) {
    throw new InvalidResponseError()
  }
  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    name: projectNonBlankString(record.name),
    channel_id: projectChannelID(record.channel_id),
    params: projectChannelParams(record.params),
    provider_url: projectNullableHTTPURL(record.provider_url),

    service_status: serviceStatus,
    service_status_reason: serviceStatusReason,
    credential_configured: projectBoolean(record.credential_configured),
    credential_status:
      record.credential_status === null
        ? null
        : projectEnum(record.credential_status, [
            'available',
            'cooldown',
            'blacklisted',
            'disabled',
          ] as const),
    model_count: projectSafeInteger(record.model_count, { minimum: 0 }),
  }
}

export function projectGroupSettings(value: unknown): GroupSettingsDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupSettingsFields)
  return {
    name: projectNonBlankString(record.name),
    channel_id: projectChannelID(record.channel_id),
    params: projectChannelParams(record.params),
    provider_url: projectNullableHTTPURL(record.provider_url),

    enabled: projectBoolean(record.enabled),
    overrides: projectRuntimeConfig(record.overrides, false),
    effective: projectRuntimeConfig(record.effective, true),
    proxy: projectProxyView(record.proxy),
    site_access: projectGroupSiteAccess(record.site_access),
  }
}

export function projectNullableSafeInteger(value: unknown): number | null {
  return value === null || value === undefined ? null : projectSafeInteger(value)
}

export function projectGroupModelCircuitBreaker(value: unknown): EntryCircuitBreakerDto | null {
  if (value === null) return null
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['blacklist_threshold', 'cooldown_seconds'])
  const result: EntryCircuitBreakerDto = {}
  if (Object.prototype.hasOwnProperty.call(record, 'blacklist_threshold')) {
    result.blacklist_threshold =
      record.blacklist_threshold === null
        ? null
        : projectSafeInteger(record.blacklist_threshold, { minimum: 1 })
  }
  if (Object.prototype.hasOwnProperty.call(record, 'cooldown_seconds')) {
    result.cooldown_seconds =
      record.cooldown_seconds === null
        ? null
        : projectSafeInteger(record.cooldown_seconds, { minimum: 0 })
  }
  return result
}

export function projectGroupModelItem(value: unknown): GroupModelItemDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupModelItemFields)
  const alias = projectString(record.alias, { allowEmpty: true })
  const aliasEnabled = projectBoolean(record.alias_enabled)
  const id = projectNonBlankString(record.id)
  const clientModel = projectNonBlankString(record.client_model)
  const testAlias = projectString(record.test_alias)
  if (!/^[a-z0-9]{6}$/u.test(testAlias)) throw new InvalidResponseError()
  if ((alias !== '') !== aliasEnabled || clientModel !== (aliasEnabled ? alias : id)) {
    throw new InvalidResponseError()
  }
  const result: GroupModelItemDto = {
    id,
    concurrency_limit: projectSafeInteger(record.concurrency_limit, {
      minimum: 0,
      maximum: 2147483647,
    }),
    alias,
    alias_enabled: aliasEnabled,
    client_model: clientModel,
    test_alias: testAlias,
    weight: projectNullableSafeInteger(record.weight),
    priority: projectNullableSafeInteger(record.priority),
    pricing_status: projectEnum(record.pricing_status, ['pending', 'configured'] as const),
  }
  if (Object.prototype.hasOwnProperty.call(record, 'entry_id')) {
    result.entry_id = projectNonBlankString(record.entry_id)
  }
  if (Object.prototype.hasOwnProperty.call(record, 'circuit_breaker')) {
    result.circuit_breaker = projectGroupModelCircuitBreaker(record.circuit_breaker)
  }
  if (Object.prototype.hasOwnProperty.call(record, 'price_id')) {
    result.price_id = projectSafeInteger(record.price_id, { minimum: 1 })
  }
  if (Object.prototype.hasOwnProperty.call(record, 'reasoning_effort')) {
    result.reasoning_effort = projectString(record.reasoning_effort, { allowEmpty: true })
  }
  if (Object.prototype.hasOwnProperty.call(record, 'enabled')) {
    result.enabled = projectBoolean(record.enabled)
  }
  return result
}

export function projectGroupModels(value: unknown): GroupModelsDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, groupModelsFields)
  const items = projectArray(record.items, projectGroupModelItem)
  const total = projectSafeInteger(record.total, { minimum: 0 })
  const pending = projectSafeInteger(record.pending, { minimum: 0 })
  // 同一对外名允许映射到多个上游模型（设计 §3）；client_model 不再要求唯一。
  if (
    items.length !== total ||
    pending > total ||
    items.filter(({ pricing_status }) => pricing_status === 'pending').length !== pending
  ) {
    throw new InvalidResponseError()
  }
  return { items, total, pending }
}
