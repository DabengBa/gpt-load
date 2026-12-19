export const requestIDPattern =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
export const statuses = ['success', 'error', 'incomplete', 'canceled'] as const
export const feedbackStatuses = ['normal', 'slow', 'faulty'] as const
export const feedbackReasons = [
  'upstream_failure',
  'first_response_slow',
  'output_rate_faulty',
  'output_rate_slow',
] as const
export const modelConsistencyValues = ['not_applicable', 'match', 'unknown', 'mismatch'] as const
// bounded 亲和观测。API 不携带原始 prompt_cache_key、前缀输入或完整 HMAC；
// affinity_key 仅允许掩码投影，以下枚举值保持既有协议。
export const affinitySources = ['none', 'prompt_cache_key', 'prompt_prefix'] as const
// cache_miss 表示适用查找路径未找到绑定，生产启用路径包含 durable read-through；
// hit 包括从持久层恢复并通过解析资格检查的绑定，实际首试仍须通过全部调度硬过滤。
// cache_unavailable 涵盖本地缓存/配置/键及持久查询/解码错误；必需持久查询失败
// 在 provider dispatch 前 fail-closed，不普通 fallback。all-disabled 跳过 store 查询，
// memory-only 测试保留本地边界。成功后的写入错误另记 affinity_binding_persist_failed。
export const affinityStates = [
  'no_signal',
  'cache_miss',
  'hit',
  'group_disabled',
  'target_unavailable',
  'cache_unavailable',
] as const
export const failureCategories = [
  'ok',
  'rate_limited',
  'model_unavailable',
  'invalid_key',
  'billing',
  'upstream_host_error',
  'client_error',
  'conversion_unsupported',
  'downstream_cancel',
  'authentication_required',
  'ambiguous',
] as const
export const actions = [
  'terminate',
  'retry',
  'cooldown_credential',
  'fail_credential',
  'skip_group',
] as const
export const routeModes = ['native', 'converted'] as const
export const dispatchStates = ['not_sent', 'maybe_sent'] as const
export const usageStates = ['complete', 'partial', 'missing', 'not_applicable'] as const
export const costStates = ['priced', 'unpriced', 'not_applicable'] as const
export const pricingCompletenessValues = [
  'complete',
  'partial',
  'unavailable',
  'not_applicable',
] as const
export const affinityOutcomeValues = [
  'hit',
  'miss',
  'fallback',
  'none',
  'disabled',
  'unavailable',
] as const
export const affinityFallbackReasonValues = [
  'none',
  'capacity',
  'target_unavailable',
  'binding_mismatch',
  'affinity_key_changed',
  'retry',
] as const
export const retryStopReasonValues = [
  'none',
  'retry_budget_exhausted',
  'failover_timeout',
  'same_provider_limit',
  'no_candidate',
  'success',
  'client_cancel',
] as const
export const receiptCodes = [
  'input',
  'cache_read',
  'cache_write_5m',
  'cache_write_1h',
  'cache_write',
  'output',
] as const
export const receiptLineStates = ['priced', 'unpriced'] as const
export const itemFields = [
  'request_id',
  'completed_at_ms',
  'access_key',
  'protocol',
  'operation',
  'upstream_protocol',
  'client_model',
  'upstream_model',
  'upstream_reported_model',
  'model_consistency',
  'reasoning',
  'status',
  'status_code',
  'stream',
  'first_response_ms',
  'duration_ms',
  'final_attempt_duration_ms',
  'feedback_status',
  'feedback_reason',
  'provider_first_response_ms',
  'provider_tokens_per_second',
  'attempt_count',
  'error_code',
  'error_summary',
  'affinity_hit',
  'resolved_affinity_credential_id',
  'first_attempt_credential_id',
  'affinity_hit_assignment_reached',
  'continuity_hit',
  'affinity_source',
  'affinity_state',
  'affinity_key',
  'affinity_outcome',
  'affinity_fallback_reason',
  'retry_stop_reason',
  'dispatch_reason_summary',
  'group_id',
  'channel_id',
  'credential_id',
  'credential_name',
  'route_mode',
  'usage_state',
  'cost_state',
  'pricing_completeness',
  'pricing_mode',
  'context_threshold_tokens',
  'input_tokens',
  'cache_read_tokens',
  'cache_write_5m_tokens',
  'cache_write_1h_tokens',
  'cache_write_unknown_tokens',
  'output_tokens',
  'thinking_tokens',
  'estimated_cost_nano_usd',
] as const
export const attemptFields = [
  'sequence',
  'group_id',
  'group_name',
  'channel_id',
  'credential_id',
  'credential_name',
  'operation',
  'route_mode',
  'upstream_model',
  'upstream_request_id',
  'dispatch_state',
  'response_started',
  'upstream_protocol',
  'reasoning',
  'status_code',
  'duration_ms',
  'failure_category',
  'failure_origin',
  'failure_scope',
  'retry_directive',
  'effect',
  'rule_id',
  'action',
  'will_retry',
  'error_code',
  'error_summary',
  'committed',
  'pricing_receipt',
  'feedback_status',
  'feedback_reason',
  'provider_first_response_ms',
  'provider_tokens_per_second',
] as const
