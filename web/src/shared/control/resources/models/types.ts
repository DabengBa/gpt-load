import type { ChannelParamsDto, GroupProtocol } from '@shared/control/types'
import type { ModelPriceDto } from '@shared/control/resources/model-prices'

export type ModelCollectionGroupStatus = 'enabled' | 'all'
export type ModelCollectionPricingStatus = 'pending' | 'configured' | 'all'
export type ModelCollectionPageSize = 10

export interface ModelCollectionFilters {
  group_status: ModelCollectionGroupStatus
  pricing_status: ModelCollectionPricingStatus
  q?: string
  page: number
  page_size: ModelCollectionPageSize
}

export interface ModelCatalogCapabilitiesDto {
  attachment: boolean | null
  reasoning: boolean | null
  tool_call: boolean | null
  structured_output: boolean | null
  temperature: boolean | null
}

export interface ModelCatalogModalitiesDto {
  input: string[]
  output: string[]
}

export interface ModelCatalogLimitsDto {
  context: number | null
  input: number | null
  output: number | null
}

export interface ModelCatalogMetadataDto {
  id: string
  name: string
  description: string
  family: string
  modalities: ModelCatalogModalitiesDto
  limits: ModelCatalogLimitsDto
  capabilities: ModelCatalogCapabilitiesDto
  release_date: string
  last_updated: string
  knowledge: string
  open_weights: boolean | null
  status: string
}

export interface ModelRouteGroupDto {
  id: number
  name: string
  channel_id: string
  params: ChannelParamsDto
  enabled: boolean
  client_protocols: GroupProtocol[]
}

export type ModelCatalogReferenceSource = 'actual_provider' | 'reference_provider'

export interface ModelCatalogReferenceDto {
  source: ModelCatalogReferenceSource
  provider_id: string
  provider_name: string
  model: ModelCatalogMetadataDto
}

export interface ModelUpstreamDto {
  model_id: string
  alias_applied: boolean
  price: ModelPriceDto
  route_groups: ModelRouteGroupDto[]
  affected_groups: ModelRouteGroupDto[]
  catalog_reference: ModelCatalogReferenceDto | null
}

export interface UpstreamModelAssociationDto {
  client_model: string
  alias_applied: boolean
  group: ModelRouteGroupDto
}

export interface UpstreamModelDetailDto {
  model_id: string
  price: ModelPriceDto
  catalog_reference: ModelCatalogReferenceDto | null
  associations: UpstreamModelAssociationDto[]
  client_model_count: number
  group_count: number
}

export interface ClientModelDto {
  client_model: string
  protocols: GroupProtocol[]
  upstream_models: ModelUpstreamDto[]
}

export interface ModelCollectionPaginationDto {
  page: number
  page_size: number
  total_items: number
  total_pages: number
}

export interface ModelCollectionSummaryDto {
  client_model_count: number
  upstream_model_count: number
  price_count: number
  pending_price_count: number
  unreferenced_price_count: number
}

export interface ModelCollectionCatalogDto {
  available: boolean
  checked_at_ms: number
  successful_fetch_at_ms: number
  error_code: string
}

export interface ModelCollectionDto {
  summary: ModelCollectionSummaryDto
  catalog: ModelCollectionCatalogDto
  items: ClientModelDto[]
  pagination: ModelCollectionPaginationDto
}
