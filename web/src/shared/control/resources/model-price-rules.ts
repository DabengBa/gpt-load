import type { ApiClient } from '@shared/http/client'
import { projectChannelID } from '@shared/control/resources/channels'

import {
  projectContextTiers,
  projectDisplayString,
  projectEpochMilliseconds,
  projectIdentityString,
  projectModeSchedules,
  projectPrices,
} from './model-prices'
import type {
  ModelPriceContextTierDto,
  ModelPriceContextTierUpdateRequest,
  ModelPriceScheduleDto,
  ModelPriceScheduleUpdateRequest,
  ModelPriceSlotsDto,
} from './model-prices'

import {
  projectArray,
  projectEnum,
  projectRecord,
  projectSafeInteger,
  projectString,
} from './projector'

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

async function upsertModelPriceRule(
  client: ApiClient,
  path: string,
  method: 'POST' | 'PUT',
  request: ModelPriceRuleUpsertRequest,
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto> {
  return projectModelPriceRule(
    await client.request(path as `/api/${string}`, {
      method,
      json: request,
      signal,
    }),
  )
}

export function createModelPriceRule(
  client: ApiClient,
  request: ModelPriceRuleUpsertRequest,
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto> {
  return upsertModelPriceRule(client, '/api/model-price-rules', 'POST', request, signal)
}

export function updateModelPriceRule(
  client: ApiClient,
  id: number,
  request: ModelPriceRuleUpsertRequest,
  signal?: AbortSignal,
): Promise<ModelPriceRuleDto> {
  return upsertModelPriceRule(client, `/api/model-price-rules/${id}`, 'PUT', request, signal)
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
