import type { ProtocolValue } from '@shared/control/protocols'
import type { AccessProtocol, FailureCategory } from '@shared/control/types'
import type { requestLogOperationValues } from '../request-logs'

type RequestLogAffinitySource = 'none' | 'prompt_cache_key' | 'prompt_prefix'
type RequestLogAffinityState =
  'no_signal' | 'cache_miss' | 'hit' | 'group_disabled' | 'target_unavailable' | 'cache_unavailable'
export type RequestLogStatus = 'success' | 'error' | 'incomplete' | 'canceled'
export type RequestLogModelConsistency = 'not_applicable' | 'match' | 'unknown' | 'mismatch'
type RequestLogAction =
  'terminate' | 'retry' | 'cooldown_credential' | 'fail_credential' | 'skip_group'
type RequestLogFailureOrigin = 'client' | 'upstream' | 'downstream' | 'internal'
type RequestLogFailureScope = 'request' | 'model' | 'credential' | 'group'
type RequestLogRetryDirective = 'none' | 'next_candidate'
type RequestLogEffect = 'none' | 'cooldown_credential' | 'record_credential_failure' | 'skip_group'
export type RequestLogUsageState = 'complete' | 'partial' | 'missing' | 'not_applicable'
export type RequestLogCostState = 'priced' | 'unpriced' | 'not_applicable'
export type RequestLogFeedbackStatus = 'normal' | 'slow' | 'faulty'
type RequestLogFeedbackReason =
  'upstream_failure' | 'first_response_slow' | 'output_rate_faulty' | 'output_rate_slow'
export type RequestLogPricingCompleteness =
  'complete' | 'partial' | 'unavailable' | 'not_applicable'
export type RequestLogRetryState = 'retried' | 'not_retried'
export type RequestLogAffinityOutcome =
  'hit' | 'miss' | 'fallback' | 'none' | 'disabled' | 'unavailable'
export type RequestLogAffinityFallbackReason =
  'none' | 'capacity' | 'target_unavailable' | 'binding_mismatch' | 'affinity_key_changed' | 'retry'
export type RequestLogRetryStopReason =
  | 'none'
  | 'retry_budget_exhausted'
  | 'failover_timeout'
  | 'same_provider_limit'
  | 'no_candidate'
  | 'success'
  | 'client_cancel'
type RequestLogReceiptLineState = 'priced' | 'unpriced'
export type RequestLogPageSize = 20 | 50 | 100
export type RequestLogOperation = (typeof requestLogOperationValues)[number]
export type RequestLogRouteMode = 'native' | 'converted'
type RequestLogDispatchState = 'not_sent' | 'maybe_sent'
export type RequestLogUpstreamProtocol = ProtocolValue
type RequestLogFailureCategory = FailureCategory | 'conversion_unsupported'

export interface RequestLogFilters {
  from_ms?: number
  to_ms?: number
  limit?: RequestLogPageSize
  group_id?: number
  channel_id?: string
  credential_id?: number
  client_model?: string
  upstream_model?: string
  model_consistency?: RequestLogModelConsistency
  access_key_id?: number
  status?: RequestLogStatus
  request_id?: string
  protocol?: AccessProtocol
  operation?: RequestLogOperation
  stream?: boolean
  final_status_code?: number
  usage_state?: RequestLogUsageState
  cost_state?: RequestLogCostState
  pricing_completeness?: RequestLogPricingCompleteness
  cache_present?: boolean
  attempt_status_code?: number
  failure_category?: RequestLogFailureCategory
  error_code?: string
  retry_state?: RequestLogRetryState
  retry_count_min?: number
  retry_count_max?: number
  first_response_min_ms?: number
  first_response_max_ms?: number
  duration_min_ms?: number
  duration_max_ms?: number
  input_tokens_min?: number
  input_tokens_max?: number
  output_tokens_min?: number
  output_tokens_max?: number
  cost_min_nano_usd?: string
  cost_max_nano_usd?: string
  affinity_key?: string
  affinity_outcome?: RequestLogAffinityOutcome
  affinity_fallback_reason?: RequestLogAffinityFallbackReason
  retry_stop_reason?: RequestLogRetryStopReason
}

export interface RequestLogPricingLineDto {
  code: 'input' | 'cache_read' | 'cache_write_5m' | 'cache_write_1h' | 'cache_write' | 'output'
  quantity: string
  rate_nano_usd_per_million: string | null
  multiplier: { numerator: string; denominator: string }
  state: RequestLogReceiptLineState
  amount_nano_usd: string | null
}

export interface RequestLogPricingReceiptDto {
  schema_version: 7
  method: 'unit_rate_sum'
  method_version: 1
  currency: 'USD'
  pricing_mode: string

  rule: { channel_id: string; model_id: string }
  context_threshold_tokens: string | null
  line_items: RequestLogPricingLineDto[]

  total_nano_usd: string
}

export interface RequestLogFeedbackDto {
  feedback_status: RequestLogFeedbackStatus | null
  feedback_reason: RequestLogFeedbackReason | null
  provider_first_response_ms: number | null
  provider_tokens_per_second: number | null
}

export interface RequestLogAttemptDto extends RequestLogFeedbackDto {
  sequence: number
  group_id: number
  group_name: string
  channel_id: string | null
  credential_id: number | null
  /** 凭据的可读标识（掩码）。凭据已删除时为空。 */
  credential_name: string
  operation: RequestLogOperation | null
  route_mode: RequestLogRouteMode | null
  upstream_model: string | null
  upstream_request_id: string | null
  dispatch_state: RequestLogDispatchState | null
  response_started: boolean
  upstream_protocol: RequestLogUpstreamProtocol | null
  reasoning: RequestLogReasoningDto | null
  status_code: number
  duration_ms: number
  failure_category: RequestLogFailureCategory
  failure_origin: RequestLogFailureOrigin | null
  failure_scope: RequestLogFailureScope | null
  retry_directive: RequestLogRetryDirective | null
  effect: RequestLogEffect | null
  rule_id: string | null
  action: RequestLogAction
  will_retry: boolean
  error_code: string
  error_summary: string
  committed: boolean
  pricing_receipt: RequestLogPricingReceiptDto | null
}

export interface RequestLogReasoningDto {
  mode: string | null
  effort: string | null
  budget_tokens: string | null
}

export interface RequestLogItemDto extends RequestLogFeedbackDto {
  request_id: string
  completed_at_ms: number
  access_key: { id: number; name: string | null; deleted: boolean }
  protocol: AccessProtocol
  operation: RequestLogOperation | null
  upstream_protocol: RequestLogUpstreamProtocol | null
  client_model: string | null
  upstream_model: string | null
  upstream_reported_model: string | null
  model_consistency: RequestLogModelConsistency
  reasoning: RequestLogReasoningDto | null
  status: RequestLogStatus
  status_code: number
  stream: boolean
  first_response_ms: number | null
  duration_ms: number
  final_attempt_duration_ms: number | null
  attempt_count: number
  error_code: string
  error_summary: string
  affinity_hit: boolean
  resolved_affinity_credential_id: number
  first_attempt_credential_id: number
  affinity_hit_assignment_reached: boolean
  continuity_hit: boolean
  affinity_source: RequestLogAffinitySource
  affinity_state: RequestLogAffinityState
  affinity_key: string | null
  affinity_outcome: RequestLogAffinityOutcome
  affinity_fallback_reason: RequestLogAffinityFallbackReason
  retry_stop_reason: RequestLogRetryStopReason
  dispatch_reason_summary: string
  group_id: number | null
  channel_id: string | null
  credential_id: number | null
  /** 凭据的可读标识（掩码）。凭据已删除时为空。 */
  credential_name: string
  route_mode: RequestLogRouteMode | null
  usage_state: RequestLogUsageState
  cost_state: RequestLogCostState
  pricing_completeness: RequestLogPricingCompleteness
  pricing_mode: string | null
  context_threshold_tokens: string | null
  input_tokens: string
  cache_read_tokens: string
  cache_write_5m_tokens: string
  cache_write_1h_tokens: string
  cache_write_unknown_tokens: string
  output_tokens: string
  // Preview field: null means the upstream did not report a breakdown.
  thinking_tokens?: string | null
  estimated_cost_nano_usd: string
}

export interface RequestLogDetailDto extends RequestLogItemDto {
  attempts: RequestLogAttemptDto[]
}

export interface RequestLogPageDto {
  items: RequestLogItemDto[]
  next_cursor: string | null
}

export interface RequestLogFacetsDto {
  groups: { id: number; name?: string }[]
  client_models: { value: string }[]
}
