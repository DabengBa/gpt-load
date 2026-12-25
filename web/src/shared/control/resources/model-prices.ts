import type { ApiClient } from '@shared/http/client'
import { ApiError, InvalidResponseError } from '@shared/http/errors'
import { projectChannelID } from '@shared/control/resources/channels'

import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEnum,
  projectEpochMilliseconds,
  projectNullableDecimalString,
  projectRecord,
  projectSafeInteger,
  projectString,
} from './projector'

type ModelPriceStatus = 'pending' | 'configured'
type ModelPriceStatusFilter = ModelPriceStatus | 'all'
type ModelPriceUsageFilter = 'in_use' | 'unreferenced' | 'all'
type ModelPriceMethod = 'auto_sync' | 'user_set' | 'user_marked_unpriced'
type ModelPriceMatchSource = 'channel_catalog_provider' | 'provider_priority_fallback'

export interface ModelPriceFilters {
  usage: ModelPriceUsageFilter
  status: ModelPriceStatusFilter
  search?: string
  page: number
  page_size: 20 | 50 | 100
}

interface ModelPriceSlotsDto {
  input: string | null
  output: string | null
  cache_read: string | null
  cache_write: string | null
}

interface ModelPriceContextTierDto {
  threshold_tokens: number
  prices: ModelPriceSlotsDto
}

export interface ModelPriceScheduleDto {
  prices: ModelPriceSlotsDto
  context_tiers: ModelPriceContextTierDto[]
}

export interface ModelPriceDto {
  id: number
  channel_id: string
  channel_name: string
  channel_mark: string
  channel_icon: string
  model_id: string
  prices: ModelPriceSlotsDto
  mode_schedules: Record<string, ModelPriceScheduleDto>
  pricing_status: ModelPriceStatus
  method: ModelPriceMethod | null
  matched_provider_id: string | null
  match_source: ModelPriceMatchSource | null
  referenced: boolean
  reference_count: number
  reference_group_count: number
  context_tiers: ModelPriceContextTierDto[]
  updated_at_ms: number
  can_reset: boolean
  can_delete: boolean
}

export interface ModelPriceContextTierUpdateRequest {
  threshold_tokens: number
  input: string | null
  output: string | null
  cache_read: string | null
  cache_write: string | null
}

export interface ModelPriceScheduleUpdateRequest {
  prices: ModelPriceSlotsDto
  context_tiers: ModelPriceContextTierUpdateRequest[]
}

export interface ModelPriceUpdateRequest {
  input: string | null
  output: string | null
  cache_read: string | null
  cache_write: string | null
  context_tiers: ModelPriceContextTierUpdateRequest[]
  mode_schedules: Record<string, ModelPriceScheduleUpdateRequest>
  confirm_unpriced: boolean
}

export type ModelPriceMutationIssue =
  | { code: 'MODEL_PRICE_UNPRICED_CONFIRMATION_REQUIRED'; id: number }
  | {
      code: 'MODEL_PRICE_REFERENCED'
      id: number
      reference_count: number
      reference_group_count: number
    }
  | { code: 'MODEL_PRICE_AUTOMATIC_DELETE_FORBIDDEN'; id: number }

const priceFields = ['input', 'output', 'cache_read', 'cache_write'] as const
const contextTierFields = ['threshold_tokens', 'prices'] as const
const modeScheduleFields = ['prices', 'context_tiers'] as const
const itemFields = [
  'id',
  'channel_id',
  'channel_name',
  'channel_mark',
  'channel_icon',
  'model_id',
  'prices',
  'mode_schedules',
  'pricing_status',
  'method',
  'matched_provider_id',
  'match_source',
  'referenced',
  'reference_count',
  'reference_group_count',
  'context_tiers',
  'updated_at_ms',
  'can_reset',
  'can_delete',
] as const
const updateFields = [
  ...priceFields,
  'context_tiers',
  'mode_schedules',
  'confirm_unpriced',
] as const

function invalidResponse(): never {
  throw new InvalidResponseError()
}

function projectIdentityString(value: unknown): string {
  const result = projectString(value)
  if (result.trim().length === 0 || /\p{Cc}/u.test(result)) invalidResponse()
  return result
}

function projectDisplayString(value: unknown): string {
  const result = projectString(value)
  if (result !== result.trim() || /\p{Cc}/u.test(result)) invalidResponse()
  return result
}

function projectPrices(value: unknown): ModelPriceSlotsDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, priceFields)
  return {
    input: projectNullableDecimalString(record.input),
    output: projectNullableDecimalString(record.output),
    cache_read: projectNullableDecimalString(record.cache_read),
    cache_write: projectNullableDecimalString(record.cache_write),
  }
}

function projectModeSchedules(value: unknown): Record<string, ModelPriceScheduleDto> {
  const record = projectRecord(value)
  const result: Record<string, ModelPriceScheduleDto> = {}
  for (const [mode, scheduleValue] of Object.entries(record)) {
    if (!/^[a-z0-9]+(?:[-_][a-z0-9]+)*$/u.test(mode) || mode === 'standard') invalidResponse()
    const schedule = projectRecord(scheduleValue)
    assertNoSecretLikeFields(schedule, modeScheduleFields)
    const prices = projectPrices(schedule.prices)
    if (Object.values(prices).every((slot) => slot === null)) invalidResponse()
    result[mode] = { prices, context_tiers: projectContextTiers(schedule.context_tiers) }
  }
  return result
}

function projectContextTier(value: unknown): ModelPriceContextTierDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, contextTierFields)
  const prices = projectPrices(record.prices)
  if (Object.values(prices).every((slot) => slot === null)) invalidResponse()
  return {
    threshold_tokens: projectSafeInteger(record.threshold_tokens, { minimum: 0 }),
    prices,
  }
}

function projectContextTiers(value: unknown): ModelPriceContextTierDto[] {
  const tiers = projectArray(value, projectContextTier)
  for (let index = 1; index < tiers.length; index += 1) {
    const previous = tiers[index - 1]
    const current = tiers[index]
    if (previous && current && current.threshold_tokens <= previous.threshold_tokens) {
      invalidResponse()
    }
  }
  return tiers
}

function projectMethod(value: unknown): ModelPriceMethod | null {
  return value === null
    ? null
    : projectEnum(value, ['auto_sync', 'user_set', 'user_marked_unpriced'] as const)
}

export function projectModelPrice(value: unknown): ModelPriceDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, itemFields)
  const result: ModelPriceDto = {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    channel_id: projectChannelID(record.channel_id),
    channel_name: projectDisplayString(record.channel_name),
    channel_mark: projectIdentityString(record.channel_mark),
    channel_icon: projectIdentityString(record.channel_icon),
    model_id: projectIdentityString(record.model_id),
    prices: projectPrices(record.prices),
    mode_schedules: projectModeSchedules(record.mode_schedules),
    pricing_status: projectEnum(record.pricing_status, ['pending', 'configured'] as const),
    method: projectMethod(record.method),
    matched_provider_id:
      record.matched_provider_id === null
        ? null
        : projectIdentityString(record.matched_provider_id),
    match_source:
      record.match_source === null
        ? null
        : projectEnum(record.match_source, [
            'channel_catalog_provider',
            'provider_priority_fallback',
          ] as const),
    referenced: projectBoolean(record.referenced),
    reference_count: projectSafeInteger(record.reference_count, { minimum: 0 }),
    reference_group_count: projectSafeInteger(record.reference_group_count, { minimum: 0 }),
    context_tiers: projectContextTiers(record.context_tiers),
    updated_at_ms: projectEpochMilliseconds(record.updated_at_ms),
    can_reset: projectBoolean(record.can_reset),
    can_delete: projectBoolean(record.can_delete),
  }
  const hasAutomaticReference = result.method === 'auto_sync'
  const hasManualMethod = result.method === 'user_set' || result.method === 'user_marked_unpriced'
  if (
    result.reference_group_count > result.reference_count ||
    result.referenced !== result.reference_count > 0 ||
    (result.pricing_status === 'pending' &&
      (result.method !== null || result.matched_provider_id !== null)) ||
    (hasAutomaticReference &&
      (result.matched_provider_id === null || result.match_source === null)) ||
    (hasManualMethod && (result.matched_provider_id !== null || result.match_source !== null)) ||
    (result.method === null &&
      (result.matched_provider_id !== null || result.match_source !== null)) ||
    ((result.matched_provider_id !== null || result.match_source !== null) &&
      !hasAutomaticReference) ||
    (result.can_delete && (!result.can_reset || result.referenced))
  ) {
    invalidResponse()
  }
  return result
}

export async function updateModelPrice(
  client: ApiClient,
  id: number,
  request: ModelPriceUpdateRequest,
  signal?: AbortSignal,
): Promise<ModelPriceDto> {
  return projectModelPrice(
    await client.request(`/api/model-prices/${id}`, {
      method: 'PUT',
      json: Object.fromEntries(updateFields.map((field) => [field, request[field]])),
      signal,
    }),
  )
}

export async function resetModelPrice(
  client: ApiClient,
  id: number,
  signal?: AbortSignal,
): Promise<ModelPriceDto> {
  return projectModelPrice(
    await client.request(`/api/model-prices/${id}/reset`, {
      method: 'POST',
      json: {},
      signal,
    }),
  )
}

export interface ModelPriceListResponseDto {
  items: ModelPriceDto[]
  page: number
  page_size: number
  total_items: number
  total_pages: number
}

export interface ModelPriceCatalogCandidateDto {
  source: 'catalog' | 'model_price'
  provider_id: string
  provider_name: string
  channel_id: string | null
  model_id: string
  model_name: string
  prices: ModelPriceSlotsDto
  context_tiers: ModelPriceContextTierDto[]
  mode_schedules: Record<string, ModelPriceScheduleDto>
}

export interface ModelPriceRuleDto {
  id: number
  channel_id: string
  channel_name: string
  pattern: string
  priority: number
  prices: ModelPriceSlotsDto
  context_tiers: ModelPriceContextTierDto[]
  mode_schedules: Record<string, ModelPriceScheduleDto>
  updated_at_ms: number
}

export interface ModelPriceRuleUpsertRequest {
  channel_id: string
  pattern: string
  priority: number
  input: string | null
  output: string | null
  cache_read: string | null
  cache_write: string | null
  context_tiers: ModelPriceContextTierUpdateRequest[]
  mode_schedules: Record<string, ModelPriceScheduleUpdateRequest>
}

export interface ModelPriceMatchPreviewDto {
  match_kind: 'exact' | 'pattern' | 'none'
  matched_pattern: string | null
  matched_rule_id: number | null
  prices: ModelPriceSlotsDto | null
  context_tiers: ModelPriceContextTierDto[]
  mode_schedules: Record<string, ModelPriceScheduleDto>
}

export async function listModelPrices(
  client: ApiClient,
  filters: ModelPriceFilters,
  signal?: AbortSignal,
): Promise<ModelPriceListResponseDto> {
  const params = new URLSearchParams({
    usage: filters.usage,
    status: filters.status,
    page: String(filters.page),
    page_size: String(filters.page_size),
  })
  const trimmed = filters.search?.trim() ?? ''
  if (trimmed.length > 0) params.set('search', trimmed)
  const record = projectRecord(
    await client.request(`/api/model-prices?${params.toString()}`, { method: 'GET', signal }),
  )
  const pagination = projectRecord(record.pagination)
  return {
    items: projectArray(record.items, projectModelPrice),
    page: projectSafeInteger(pagination.page, { minimum: 1 }),
    page_size: projectSafeInteger(pagination.page_size, { minimum: 1 }),
    total_items: projectSafeInteger(pagination.total_items, { minimum: 0 }),
    total_pages: projectSafeInteger(pagination.total_pages, { minimum: 0 }),
  }
}

function projectCatalogCandidate(value: unknown): ModelPriceCatalogCandidateDto {
  const record = projectRecord(value)
  return {
    source: projectEnum(record.source, ['catalog', 'model_price'] as const),
    provider_id: projectIdentityString(record.provider_id),
    provider_name: projectDisplayString(record.provider_name),
    channel_id: record.channel_id === null ? null : projectChannelID(record.channel_id),
    model_id: projectIdentityString(record.model_id),
    model_name: projectDisplayString(record.model_name),
    prices: projectPrices(record.prices),
    context_tiers: projectContextTiers(record.context_tiers),
    mode_schedules: projectModeSchedules(record.mode_schedules),
  }
}

export async function searchModelPriceCatalog(
  client: ApiClient,
  query: string,
  limit = 20,
  signal?: AbortSignal,
): Promise<ModelPriceCatalogCandidateDto[]> {
  const params = new URLSearchParams({ limit: String(limit) })
  const trimmed = query.trim()
  if (trimmed.length > 0) params.set('q', trimmed)
  const record = projectRecord(
    await client.request(`/api/model-prices/catalog?${params.toString()}`, {
      method: 'GET',
      signal,
    }),
  )
  return projectArray(record.items, projectCatalogCandidate)
}

function projectModelPriceRule(value: unknown): ModelPriceRuleDto {
  const record = projectRecord(value)
  const channelID = projectString(record.channel_id)
  return {
    id: projectSafeInteger(record.id, { minimum: 1 }),
    channel_id: channelID === '' ? '' : projectChannelID(channelID),
    channel_name: projectDisplayString(record.channel_name),
    pattern: projectIdentityString(record.pattern),
    priority: projectSafeInteger(record.priority, { minimum: -10_000, maximum: 10_000 }),
    prices: projectPrices(record.prices),
    context_tiers: projectContextTiers(record.context_tiers),
    mode_schedules: projectModeSchedules(record.mode_schedules),
    updated_at_ms: projectEpochMilliseconds(record.updated_at_ms),
  }
}

export async function listModelPriceRules(
  client: ApiClient,
  search = '',
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto[]> {
  const params = new URLSearchParams()
  const trimmed = search.trim()
  if (trimmed.length > 0) params.set('search', trimmed)
  const suffix = params.toString()
  const record = projectRecord(
    await client.request(
      suffix === '' ? '/api/model-price-rules' : `/api/model-price-rules?${suffix}`,
      { method: 'GET', signal },
    ),
  )
  return projectArray(record.items, projectModelPriceRule)
}

export async function createModelPriceRule(
  client: ApiClient,
  request: ModelPriceRuleUpsertRequest,
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto> {
  return projectModelPriceRule(
    await client.request('/api/model-price-rules', {
      method: 'POST',
      json: request,
      signal,
    }),
  )
}

export async function updateModelPriceRule(
  client: ApiClient,
  id: number,
  request: ModelPriceRuleUpsertRequest,
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto> {
  return projectModelPriceRule(
    await client.request(`/api/model-price-rules/${id}`, {
      method: 'PUT',
      json: request,
      signal,
    }),
  )
}

export function deleteModelPriceRule(
  client: ApiClient,
  id: number,
  signal?: AbortSignal,
): Promise<void> {
  return client.request<void>(`/api/model-price-rules/${id}`, { method: 'DELETE', signal })
}

export async function previewModelPriceMatch(
  client: ApiClient,
  channelID: string,
  modelID: string,
  signal?: AbortSignal,
): Promise<ModelPriceMatchPreviewDto> {
  const record = projectRecord(
    await client.request('/api/model-price-rules/preview', {
      method: 'POST',
      json: { channel_id: channelID, model_id: modelID },
      signal,
    }),
  )
  return {
    match_kind: projectEnum(record.match_kind, ['exact', 'pattern', 'none'] as const),
    matched_pattern:
      record.matched_pattern === null ? null : projectIdentityString(record.matched_pattern),
    matched_rule_id:
      record.matched_rule_id === null
        ? null
        : projectSafeInteger(record.matched_rule_id, { minimum: 1 }),
    prices: record.prices === null ? null : projectPrices(record.prices),
    context_tiers: projectContextTiers(record.context_tiers),
    mode_schedules: projectModeSchedules(record.mode_schedules),
  }
}

export function deleteModelPrice(
  client: ApiClient,
  id: number,
  signal?: AbortSignal,
): Promise<void> {
  return client.request<void>(`/api/model-prices/${id}`, { method: 'DELETE', signal })
}

function projectIssueID(data: Record<string, unknown>): number {
  return projectSafeInteger(data.id, { minimum: 1 })
}

export function projectModelPriceMutationIssue(
  error: unknown,
): ModelPriceMutationIssue | undefined {
  if (!(error instanceof ApiError)) return undefined
  if (
    error.code !== 'MODEL_PRICE_UNPRICED_CONFIRMATION_REQUIRED' &&
    error.code !== 'MODEL_PRICE_REFERENCED' &&
    error.code !== 'MODEL_PRICE_AUTOMATIC_DELETE_FORBIDDEN'
  ) {
    return undefined
  }
  const data = projectRecord(error.data)
  if (error.code === 'MODEL_PRICE_REFERENCED') {
    assertNoSecretLikeFields(data, ['id', 'reference_count', 'reference_group_count'])
    const referenceCount = projectSafeInteger(data.reference_count, { minimum: 1 })
    const referenceGroupCount = projectSafeInteger(data.reference_group_count, {
      minimum: 1,
      maximum: referenceCount,
    })
    return {
      code: error.code,
      id: projectIssueID(data),
      reference_count: referenceCount,
      reference_group_count: referenceGroupCount,
    }
  }
  assertNoSecretLikeFields(data, ['id'])
  return { code: error.code, id: projectIssueID(data) }
}
