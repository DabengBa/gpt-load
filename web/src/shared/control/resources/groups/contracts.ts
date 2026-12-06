import type {
  ChannelParamsDto,
  EntryCircuitBreakerDto,
  GroupRuntimeConfigDto,
  GroupSiteAccessPatchInput,
  ProxyConfigInput,
  ProxyMutation,
} from '@shared/control/types'
import type { ModelCandidate } from '@shared/control/resources/providers'
import {
  assertNoSecretLikeFields,
  projectEnum,
  projectRecord,
  projectSafeInteger,
} from '../projector'
import { projectNonBlankString } from './config-projection'

export const groupSummaryFields = [
  'id',
  'name',

  'channel_id',
  'params',
  'provider_url',
  'service_status',
  'service_status_reason',
  'credential_configured',
  'credential_status',
  'model_count',
] as const
export const groupSettingsFields = [
  'name',

  'channel_id',
  'params',
  'provider_url',
  'enabled',
  'overrides',
  'effective',
  'proxy',
  'site_access',
] as const
export const groupModelsFields = ['items', 'total', 'pending'] as const
export const groupModelItemFields = [
  'id',
  'concurrency_limit',
  'alias',
  'alias_enabled',
  'client_model',
  'test_alias',
  'entry_id',
  'weight',
  'priority',
  'circuit_breaker',
  'pricing_status',
  'price_id',
  'reasoning_effort',
  'enabled',
] as const
export const groupCollectionFields = ['observed_at_ms', 'summary', 'items', 'pagination'] as const
export const groupCollectionSummaryFields = [
  'total',
  'available',
  'unavailable',
  'disabled',
] as const
export const groupCollectionItemFields = [
  'id',
  'name',

  'channel_id',
  'params',
  'provider_url',
  'status',
  'model_count',
  'client_model_count',
  'credential_configured',
  'credential_status',
  'site_info',
] as const
export const groupCollectionPaginationFields = [
  'page',
  'page_size',
  'total_items',
  'total_pages',
] as const
export const groupOptionFields = [
  'id',
  'name',
  'channel_id',
  'params',
  'provider_url',
  'enabled',
  'models',
] as const

export const groupCollectionStatuses = ['available', 'unavailable', 'disabled'] as const
export const groupUnavailableReasons = ['no_available_credentials', 'no_models'] as const
export const groupSiteInfoStatuses = ['unconfigured', 'pending', 'ok', 'error'] as const
export const groupSiteInfoFields = [
  'status',
  'site_root_url',
  'site_name',
  'remaining_amount',
  'currency_symbol',
  'effective_group',
  'group_ratio',
  'fetched_at_ms',
  'last_error',
] as const
export const groupSiteInfoSnapshotFields = [...groupSiteInfoFields, 'announcement_count'] as const
export const groupSiteAccessFields = [
  'user_id',
  // aislop-ignore-next-line ai-slop/hardcoded-id -- Stable wire field, not a deployment ID.
  'token_configured',
  'site_root_url',
  'snapshot',
] as const
/**
 * The backend re-reads each site on its own 60 minute cadence and only exposes the
 * result after that tick, so a client interval matching 60 minutes can land just
 * before the tick and stay stale for almost an hour. Visible pages therefore poll
 * once a minute — the backend resolver ticks once a minute — and `pending` waits for
 * the first fetch.
 */
export const siteInfoPendingRefetchIntervalMs = 2_000
export const siteInfoVisibleRefetchIntervalMs = 60_000
export const runtimeSettingFields = [
  'first_byte_timeout',
  'request_timeout',
  'stream_idle_timeout',
  'blacklist_threshold',
  'header_rules',
  'affinity_enabled',
  'responses_websocket_enabled',
  'responses_reasoning_status_filter_enabled',
] as const
export const groupRuntimeSettingFields = [...runtimeSettingFields, 'parameter_overrides'] as const

export type {
  HeaderRulesDto,
  GroupRuntimeConfigDto,
  GroupEffectiveConfigDto,
  GroupModelItemDto,
  GroupModelsDto,
  GroupSettingsDto,
  GroupSummaryDto,
} from '@shared/control/types'

export type GroupSettingsUpdateRequest = Partial<{
  name: string
  channel_id: string
  params: ChannelParamsDto
  provider_url: string | null
  enabled: boolean
  overrides: GroupRuntimeConfigDto
  proxy: ProxyMutation
  site_access: GroupSiteAccessPatchInput
}>

export interface AccessKeyReferenceDto {
  id: number
  name: string
}

export interface GroupInUseData {
  access_keys: AccessKeyReferenceDto[]
}

export type ModelDiscoveryRequest =
  | { channel_id: string; params: ChannelParamsDto; credentials?: string; proxy?: ProxyConfigInput }
  | { group_id: number; credentials?: string }
  | {
      group_id: number
      connection_test: true
      channel_id: string
      params: ChannelParamsDto
      credentials?: string
      credentials_mode?: 'saved' | 'temporary'
      proxy?: ProxyConfigInput
    }

export interface ModelDiscoveryResult {
  models: ModelCandidate[]
  base_url_suggestion?: ModelDiscoveryBaseURLSuggestion
}

/**
 * Alternative base URL tested after the original target returned HTTP 404.
 * HTTP 200 confirms model discovery; 401/403 is an unverified suggestion.
 */
export interface ModelDiscoveryBaseURLSuggestion {
  base_url: string
  status_code: number
}

export interface GroupModelUpdateDto {
  id: string
  concurrency_limit?: number
  alias: string
  alias_enabled: boolean
  entry_id?: string
  weight?: number | null
  priority?: number | null
  circuit_breaker?: EntryCircuitBreakerDto | null
  reasoning_effort?: string | null
  enabled?: boolean
}

export interface GroupModelsReplaceRequest {
  models: GroupModelUpdateDto[]
}

export interface GroupCreateRequest {
  name?: string
  channel_id: string
  params: ChannelParamsDto
  provider_url?: string | null
  models: GroupModelUpdateDto[]
  credential?: string
  proxy?: ProxyConfigInput
  site_access?: { user_id: string; access_token: string }
  confirm_same_target: boolean
}

export interface GroupCreateResult {
  group_id: number
  group_name: string
  credential_id: number
}

export interface GroupCopyResult {
  group_id: number
  group_name: string
  credential_id: number | null
}

export interface CredentialImportRequest {
  credential: string
}

export interface CredentialImportResult {
  group_id: number
  credential_id: number
}

export const credentialValidationReasonCodes = [
  'unknown_field',
  'required',
  'invalid_type',
  'invalid_json',
  'missing_required_field',
  'conflicting_auth_methods',
  'incomplete_auth_method',
  'invalid_value',
] as const

export interface CredentialValidationData {
  entry: number
  field: string
  reason_code: (typeof credentialValidationReasonCodes)[number]
}

export interface SameTargetConflictData {
  groups: Array<{ id: number; name: string }>
}

export function readCredentialValidationData(value: unknown): CredentialValidationData | null {
  try {
    const record = projectRecord(value)
    assertNoSecretLikeFields(record, ['entry', 'field', 'reason_code'])
    return {
      entry: projectSafeInteger(record.entry, { minimum: 1, maximum: 1_000 }),
      field: projectNonBlankString(record.field),
      reason_code: projectEnum(record.reason_code, credentialValidationReasonCodes),
    }
  } catch {
    return null
  }
}
