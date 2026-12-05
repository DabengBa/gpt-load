import type { AccessKeyCollectionItemDto, AccessProtocol } from '@shared/control/types'

export type HomeRange = '24h' | '30d'
export type HomeStatisticsGranularity = 'hour' | 'day'

export interface HomeBaseDto {
  server_now_ms: number
  started_at_ms: number
  version: string
  inventory: {
    group_count: number
    credential_count: number
    available_credential_count: number
    model_count: number
  }
  access_keys: Array<{
    id: number
    name: string
    masked_key: string
    protocols: AccessProtocol[]
  }>
  current_access_key: AccessKeyCollectionItemDto | null
}

export interface HomeStatisticsSummary {
  request_count: number
  success_count: number
  failure_count: number
  total_tokens: number
  input_tokens: number
  cache_read_tokens: number
  cache_write_unknown_tokens: number
  estimated_cost_nano_usd: string
  usage_missing_count: number
  partial_count: number
  unpriced_request_count: number
  pricing_partial_count: number
}

export interface HomeTrendPoint {
  bucket_start_ms: number
  bucket_end_ms: number
  request_count: number
  failure_count: number
}

export interface HomeStatisticsRef {
  id: number
  name: string | null
  deleted: boolean
}

export interface HomeModelRanking {
  model: string
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: string
}

export interface HomeGroupRanking {
  group: HomeStatisticsRef
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: string
}

export interface HomeAccessKeyRanking {
  access_key: HomeStatisticsRef
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: string
}

export interface HomeRankings {
  models: HomeModelRanking[]
  groups: HomeGroupRanking[]
  access_keys: HomeAccessKeyRanking[]
}

export interface HomeStatisticsDto {
  range: HomeRange
  granularity: HomeStatisticsGranularity
  from_ms: number
  to_ms: number
  observed_at_ms: number
  summary: HomeStatisticsSummary
  series: HomeTrendPoint[]
  rankings: HomeRankings
}
