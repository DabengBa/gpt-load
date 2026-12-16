import { timeRanges, type TimeRange } from '@shared/lib/time'

export type UsageDistributionDimension = 'group' | 'model' | 'access_key'
export type UsageDistributionMetric = 'requests' | 'tokens' | 'cost'
export const usageRanges = timeRanges
export type UsageRange = TimeRange

export type UsageBreakdownPageSize = 20 | 50 | 100
const usageBreakdownSortValues = [
  'client_model',
  'model',
  'group',
  'channel',
  'request_count',
  'success_count',
  'failure_count',
  'attempt_count',
  'attempt_failure_count',
  'normal_attempt_count',
  'slow_attempt_count',
  'faulty_attempt_count',
  'success_rate',
  'cache_rate',
  // aislop-ignore-next-line ai-slop/hardcoded-id -- Stable sort wire value, not a deployment ID.
  'token_efficiency',
  'average_duration_ms',
  'average_first_response_ms',
  'uncached_input_tokens',
  'cache_read_tokens',
  'output_tokens',
  'total_tokens',
  'estimated_cost_nano_usd',
] as const
export type UsageBreakdownSort = (typeof usageBreakdownSortValues)[number]
export type UsageBreakdownSortDirection = 'asc' | 'desc'

export const defaultUsageBreakdownSort: UsageBreakdownSort = 'estimated_cost_nano_usd'

export function normalizeUsageBreakdownSort(value: unknown): UsageBreakdownSort {
  return usageBreakdownSortValues.find((sort) => sort === value) ?? defaultUsageBreakdownSort
}

export function defaultUsageBreakdownSortDirectionFor(
  sort: UsageBreakdownSort,
): UsageBreakdownSortDirection {
  return sort === 'client_model' || sort === 'model' || sort === 'group' || sort === 'channel'
    ? 'asc'
    : 'desc'
}

export function normalizeUsageBreakdownSortDirection(
  value: unknown,
  sort: UsageBreakdownSort,
): UsageBreakdownSortDirection {
  if (value === 'asc' || value === 'desc') return value
  return defaultUsageBreakdownSortDirectionFor(sort)
}

export interface UsageFilters {
  range: UsageRange
  group_id?: number
  channel_id?: string
  credential_id?: number
  upstream_model?: string
  client_model?: string
  breakdown_page?: number
  breakdown_page_size?: UsageBreakdownPageSize
  breakdown_sort?: UsageBreakdownSort
  breakdown_sort_direction?: UsageBreakdownSortDirection
}

export interface UsageAggregateDto {
  request_count: number
  success_count: number
  failure_count: number
  uncached_input_tokens: number
  cache_read_tokens: number
  cache_write_5m_tokens: number
  cache_write_1h_tokens: number
  cache_write_unknown_tokens: number
  output_tokens: number
  // A subset of output_tokens, not an additive total.
  thinking_tokens?: number
  total_tokens: number
  estimated_cost_nano_usd: string
  duration_ms_total: number
  duration_sample_count: number
  first_response_ms_total: number
  first_response_sample_count: number
  usage_missing_count: number
  partial_count: number
  unpriced_request_count: number
  pricing_partial_count: number
  success_output_tokens: number
  success_duration_ms_total: number
  success_efficiency_sample_count: number
}

export interface UsageDistributionAggregateDto {
  request_count: number
  total_tokens: number
  estimated_cost_nano_usd: string
}

export interface UsageAffinityOutcomeDto {
  sample_count: number
  retried_count: number
  priced_sample_count: number
  uncached_input_tokens: number
  cache_read_tokens: number
  cache_write_5m_tokens: number
  cache_write_1h_tokens: number
  cache_write_unknown_tokens: number
  output_tokens: number
  normalized_input_tokens: number
  estimated_cost_nano_usd: string
  cache_read_share_basis_points: number | null
  request_first_response_sample_count: number
  request_first_response_label: string
  request_first_response_p50_ms: number | null
  request_first_response_p95_ms: number | null
  final_attempt_first_response_count: number
  final_attempt_first_response_label: string
  final_attempt_first_response_p50_ms: number | null
  final_attempt_first_response_p95_ms: number | null
  cache_net_savings_nano_usd: string | null
}

export interface UsageAffinityComparisonGroupDto {
  client_model: string
  channel_id: string
  upstream_model: string
  protocol: string
  operation: string
  stream: boolean
  hit_count: number
  miss_count: number
  fallback_count: number
  hit: UsageAffinityOutcomeDto
  miss: UsageAffinityOutcomeDto
  fallback: UsageAffinityOutcomeDto
  routing_reuse_rate_basis_points: number | null
  routing_bypass_rate_basis_points: number | null
  cache_read_delta_basis_points: number | null
}

export interface UsageReportDto {
  range: UsageRange
  granularity: 'hour' | 'day'
  bucket_width_ms: number
  from_ms: number
  to_ms: number
  observed_at_ms: number
  summary: UsageAggregateDto
  series: Array<UsageAggregateDto & { bucket_start_ms: number; bucket_end_ms: number }>
  distributions: {
    group?: Record<UsageDistributionMetric, UsageDistributionDto>
    model: Record<UsageDistributionMetric, UsageDistributionDto>
    access_key?: Record<UsageDistributionMetric, UsageDistributionDto>
  }
  collection_health: {
    scope: 'current_process' | 'access_key'
    dropped_total: number
    write_failure_total: number
    last_write_failure_at_ms: number | null
  }
  breakdown: UsageBreakdownDto
  affinity_comparison: UsageAffinityComparisonGroupDto[]
  affinity_detail_retained: boolean
}

type UsageBreakdownScope = 'admin' | 'access_key'

export interface UsageAttemptAggregateDto {
  attempt_count: number
  attempt_failure_count: number
  normal_attempt_count: number
  slow_attempt_count: number
  faulty_attempt_count: number
}

export interface UsageBreakdownRowDto extends UsageAggregateDto, UsageAttemptAggregateDto {
  model: string
  client_model: string | null
  group_id?: number
  channel_id?: string
  history?: UsageHistoryPointDto[]
}

export interface UsageHistoryPointDto {
  bucket_start_ms: number
  bucket_end_ms: number
  request_count: number
  success_count: number
}

export interface UsageBreakdownDto {
  scope: UsageBreakdownScope
  rows: UsageBreakdownRowDto[]
  total: UsageAggregateDto
  attempt_total: UsageAttemptAggregateDto
  pagination: {
    page: number
    page_size: UsageBreakdownPageSize
    total_items: number
    total_pages: number
  }
}

export interface UsageDistributionDto {
  dimension: UsageDistributionDimension
  metric: UsageDistributionMetric
  items: Array<
    UsageDistributionAggregateDto & {
      group_id?: number
      model?: string
      access_key_id?: number
    }
  >
  other: UsageDistributionAggregateDto | null
}
