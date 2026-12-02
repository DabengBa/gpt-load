import { keepPreviousData, type QueryFunctionContext } from '@tanstack/query-core'

import type { ApiClient } from '@shared/http/client'
import { enabledDataProtocols, type ProtocolValue } from '@shared/control/protocols'
import type { AccessProtocol, FailureCategory } from '@shared/control/types'
import { InvalidResponseError } from '@shared/http/errors'
import { controlQueryKeys } from '@shared/control/query-keys'
import { projectChannelID } from '@shared/control/resources/channels'

import { projectRequestLogAffinityKey } from '@shared/domain/monitor/request-log-affinity'

import { normalizeRequestLogFilters, requestLogFilterFields } from './request-log-filters'

import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEpochMilliseconds,
  projectEnum,
  projectFiniteNumber,
  projectInt64String,
  projectNonNegativeInt64String,
  projectRecord,
  projectSafeInteger,
  projectString,
} from './projector'

export type RequestLogAffinitySource = 'none' | 'prompt_cache_key' | 'prompt_prefix'
export type RequestLogAffinityState =
  'no_signal' | 'cache_miss' | 'hit' | 'group_disabled' | 'target_unavailable' | 'cache_unavailable'
export type RequestLogStatus = 'success' | 'error' | 'incomplete' | 'canceled'
export type RequestLogModelConsistency = 'not_applicable' | 'match' | 'unknown' | 'mismatch'
export type RequestLogAction =
  'terminate' | 'retry' | 'cooldown_credential' | 'fail_credential' | 'skip_group'
export type RequestLogFailureOrigin = 'client' | 'upstream' | 'downstream' | 'internal'
export type RequestLogFailureScope = 'request' | 'model' | 'credential' | 'group'
export type RequestLogRetryDirective = 'none' | 'next_candidate'
export type RequestLogEffect =
  'none' | 'cooldown_credential' | 'record_credential_failure' | 'skip_group'
export type RequestLogUsageState = 'complete' | 'partial' | 'missing' | 'not_applicable'
export type RequestLogCostState = 'priced' | 'unpriced' | 'not_applicable'
export type RequestLogFeedbackStatus = 'normal' | 'slow' | 'faulty'
export type RequestLogFeedbackReason =
  'upstream_failure' | 'first_response_slow' | 'output_rate_faulty' | 'output_rate_slow'
export type RequestLogPricingCompleteness =
  'complete' | 'partial' | 'unavailable' | 'not_applicable'
export type RequestLogRetryState = 'retried' | 'not_retried'
export type RequestLogReceiptLineState = 'priced' | 'unpriced'
export type RequestLogPageSize = 20 | 50 | 100
// Request-log operations are the client route operations plus the diagnostic
// executions that only exist as real upstream requests (fingerprint
// challenges). They are not channel routes, so they are listed here instead of
// in the channel contract.
export const requestLogOperationValues = [
  'chat_completion',
  'responses_create',
  'responses_retrieve',
  'responses_delete',
  'responses_cancel',
  'responses_input_items',
  'responses_compact',
  'responses_input_tokens',
  'count_tokens',
  'responses_passthrough',
  'images_generate',
  'images_edit',
  'embeddings_create',
  'rerank',
  'list_models',
  'probe',
  'modeltrace',
] as const

export type RequestLogOperation = (typeof requestLogOperationValues)[number]
export type RequestLogRouteMode = 'native' | 'converted'
export type RequestLogDispatchState = 'not_sent' | 'maybe_sent'
export type RequestLogUpstreamProtocol = ProtocolValue
export type RequestLogFailureCategory = FailureCategory | 'conversion_unsupported'

export type { FailureCategory } from '@shared/control/types'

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

const requestIDPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
const statuses = ['success', 'error', 'incomplete', 'canceled'] as const
const feedbackStatuses = ['normal', 'slow', 'faulty'] as const
const feedbackReasons = [
  'upstream_failure',
  'first_response_slow',
  'output_rate_faulty',
  'output_rate_slow',
] as const
const modelConsistencyValues = ['not_applicable', 'match', 'unknown', 'mismatch'] as const
// bounded 亲和观测。API 不携带原始 prompt_cache_key、前缀输入或完整 HMAC；
// affinity_key 仅允许掩码投影，以下枚举值保持既有协议。
const affinitySources = ['none', 'prompt_cache_key', 'prompt_prefix'] as const
// cache_miss 表示适用查找路径未找到绑定，生产启用路径包含 durable read-through；
// hit 包括从持久层恢复并通过解析资格检查的绑定，实际首试仍须通过全部调度硬过滤。
// cache_unavailable 涵盖本地缓存/配置/键及持久查询/解码错误；必需持久查询失败
// 在 provider dispatch 前 fail-closed，不普通 fallback。all-disabled 跳过 store 查询，
// memory-only 测试保留本地边界。成功后的写入错误另记 affinity_binding_persist_failed。
const affinityStates = [
  'no_signal',
  'cache_miss',
  'hit',
  'group_disabled',
  'target_unavailable',
  'cache_unavailable',
] as const
const failureCategories = [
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
const actions = [
  'terminate',
  'retry',
  'cooldown_credential',
  'fail_credential',
  'skip_group',
] as const
const routeModes = ['native', 'converted'] as const
const dispatchStates = ['not_sent', 'maybe_sent'] as const
const usageStates = ['complete', 'partial', 'missing', 'not_applicable'] as const
const costStates = ['priced', 'unpriced', 'not_applicable'] as const
const pricingCompletenessValues = ['complete', 'partial', 'unavailable', 'not_applicable'] as const
const receiptCodes = [
  'input',
  'cache_read',
  'cache_write_5m',
  'cache_write_1h',
  'cache_write',
  'output',
] as const
const receiptLineStates = ['priced', 'unpriced'] as const
const itemFields = [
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

function invalidResponse(): never {
  throw new InvalidResponseError()
}

function projectNonBlankString(value: unknown): string {
  const result = projectString(value)
  if (result.trim().length === 0) invalidResponse()
  return result
}

function projectPricingMode(value: unknown): string {
  const result = projectNonBlankString(value)
  if (!/^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$/.test(result)) invalidResponse()
  return result
}

function projectNullableModel(value: unknown): string | null {
  return value === null ? null : projectNonBlankString(value)
}

function projectRequestID(value: unknown): string {
  const result = projectString(value)
  if (!requestIDPattern.test(result)) invalidResponse()
  return result
}

function projectStatusCode(value: unknown): number {
  return projectSafeInteger(value, { minimum: 0, maximum: 999 })
}

function projectAccessKey(value: unknown): RequestLogItemDto['access_key'] {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['id', 'name', 'deleted'])
  return {
    // id = 0 是控制面观察（模型测活、凭据测活），没有对应的访问密钥。
    id: projectSafeInteger(record.id, { minimum: 0 }),
    name: record.name === null ? null : projectNonBlankString(record.name),
    deleted: projectBoolean(record.deleted),
  }
}

function projectPricingLine(lineValue: unknown): RequestLogPricingLineDto {
  const line = projectRecord(lineValue)
  assertNoSecretLikeFields(line, [
    'code',
    'quantity',
    'rate_nano_usd_per_million',
    'multiplier',
    'state',
    'amount_nano_usd',
  ])
  const multiplier = projectRecord(line.multiplier)
  assertNoSecretLikeFields(multiplier, ['numerator', 'denominator'])
  const numerator = projectNonNegativeInt64String(multiplier.numerator)
  const denominator = projectNonNegativeInt64String(multiplier.denominator)
  if (numerator === '0' || denominator === '0') invalidResponse()
  return {
    code: projectEnum(line.code, receiptCodes),
    quantity: projectNonNegativeInt64String(line.quantity),
    rate_nano_usd_per_million:
      line.rate_nano_usd_per_million === null
        ? null
        : projectNonNegativeInt64String(line.rate_nano_usd_per_million),
    multiplier: {
      numerator,
      denominator,
    },
    state: projectEnum(line.state, receiptLineStates),
    amount_nano_usd:
      line.amount_nano_usd === null ? null : projectNonNegativeInt64String(line.amount_nano_usd),
  }
}

function projectPricingReceipt(value: unknown): RequestLogPricingReceiptDto | null {
  if (value === null) return null
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, [
    'schema_version',
    'method',
    'method_version',
    'currency',
    'pricing_mode',

    'rule',
    'context_threshold_tokens',
    'line_items',

    'total_nano_usd',
  ])
  const rule = projectRecord(record.rule)
  assertNoSecretLikeFields(rule, ['channel_id', 'model_id'])
  const lines = projectArray(record.line_items, projectPricingLine)
  const schemaVersion = projectSafeInteger(record.schema_version, { minimum: 7, maximum: 7 }) as 7
  if (record.price_multipliers !== undefined || record.base_total_nano_usd !== undefined)
    invalidResponse()
  const channelID = projectChannelID(rule.channel_id)
  return {
    schema_version: schemaVersion,
    method: projectEnum(record.method, ['unit_rate_sum'] as const),
    method_version: projectSafeInteger(record.method_version, { minimum: 1, maximum: 1 }) as 1,
    currency: projectEnum(record.currency, ['USD'] as const),
    pricing_mode: projectPricingMode(record.pricing_mode),

    rule: {
      channel_id: channelID,
      model_id: projectNonBlankString(rule.model_id),
    },
    context_threshold_tokens:
      record.context_threshold_tokens === null
        ? null
        : projectNonNegativeInt64String(record.context_threshold_tokens),
    line_items: lines,

    total_nano_usd: projectNonNegativeInt64String(record.total_nano_usd),
  }
}

function projectRequestLogFeedback(record: Record<string, unknown>): RequestLogFeedbackDto {
  return {
    feedback_status:
      record.feedback_status === null
        ? null
        : projectEnum(record.feedback_status, feedbackStatuses),
    feedback_reason:
      record.feedback_reason === null ? null : projectEnum(record.feedback_reason, feedbackReasons),
    provider_first_response_ms:
      record.provider_first_response_ms === null
        ? null
        : projectSafeInteger(record.provider_first_response_ms, { minimum: 0 }),
    provider_tokens_per_second:
      record.provider_tokens_per_second === null
        ? null
        : projectFiniteNumber(record.provider_tokens_per_second, { minimum: 0 }),
  }
}

function projectAttempt(value: unknown): RequestLogAttemptDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, [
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
  ])
  return {
    sequence: projectSafeInteger(record.sequence, { minimum: 1 }),
    group_id: projectSafeInteger(record.group_id, { minimum: 1 }),
    group_name: projectNonBlankString(record.group_name),
    channel_id: record.channel_id === null ? null : projectChannelID(record.channel_id),
    credential_id:
      record.credential_id === null
        ? null
        : projectSafeInteger(record.credential_id, { minimum: 1 }),
    credential_name: projectString(record.credential_name, { allowEmpty: true }),
    operation:
      record.operation === null ? null : projectEnum(record.operation, requestLogOperationValues),
    route_mode: record.route_mode === null ? null : projectEnum(record.route_mode, routeModes),
    upstream_model: projectNullableModel(record.upstream_model),
    upstream_request_id: projectNullableModel(record.upstream_request_id),
    dispatch_state:
      record.dispatch_state === null ? null : projectEnum(record.dispatch_state, dispatchStates),
    response_started: projectBoolean(record.response_started),
    upstream_protocol:
      record.upstream_protocol === null
        ? null
        : projectEnum(record.upstream_protocol, enabledDataProtocols),
    reasoning: projectReasoning(record.reasoning),
    status_code: projectStatusCode(record.status_code),
    duration_ms: projectSafeInteger(record.duration_ms, { minimum: 0 }),
    failure_category: projectEnum(record.failure_category, failureCategories),
    failure_origin:
      record.failure_origin === null
        ? null
        : projectEnum(record.failure_origin, ['client', 'upstream', 'downstream', 'internal']),
    failure_scope:
      record.failure_scope === null
        ? null
        : projectEnum(record.failure_scope, ['request', 'model', 'credential', 'group']),
    retry_directive:
      record.retry_directive === null
        ? null
        : projectEnum(record.retry_directive, ['none', 'next_candidate']),
    effect:
      record.effect === null
        ? null
        : projectEnum(record.effect, [
            'none',
            'cooldown_credential',
            'record_credential_failure',
            'skip_group',
          ]),
    rule_id: record.rule_id === null ? null : projectNonBlankString(record.rule_id),
    action: projectEnum(record.action, actions),
    will_retry: projectBoolean(record.will_retry),
    error_code: projectString(record.error_code, { allowEmpty: true }),
    error_summary: projectString(record.error_summary, { allowEmpty: true }),
    committed: projectBoolean(record.committed),
    pricing_receipt: projectPricingReceipt(record.pricing_receipt),
    ...projectRequestLogFeedback(record),
  }
}

function projectReasoning(value: unknown): RequestLogReasoningDto | null {
  if (value === null) return null
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['mode', 'effort', 'budget_tokens'])
  const mode = record.mode === null ? null : projectNonBlankString(record.mode)
  const effort = record.effort === null ? null : projectNonBlankString(record.effort)
  const budgetTokens =
    record.budget_tokens === null ? null : projectInt64String(record.budget_tokens)
  if (mode === null && effort === null && budgetTokens === null) invalidResponse()
  return { mode, effort, budget_tokens: budgetTokens }
}

function projectUsageCost(record: Record<string, unknown>) {
  const usageState = projectEnum(record.usage_state, usageStates)
  const costState = projectEnum(record.cost_state, costStates)
  const pricingCompleteness = projectEnum(record.pricing_completeness, pricingCompletenessValues)
  const validCombination =
    ((usageState === 'complete' || usageState === 'partial') &&
      ((costState === 'priced' &&
        (pricingCompleteness === 'complete' || pricingCompleteness === 'partial')) ||
        (costState === 'unpriced' && pricingCompleteness === 'unavailable'))) ||
    (usageState === 'missing' &&
      costState === 'unpriced' &&
      pricingCompleteness === 'unavailable') ||
    (usageState === 'not_applicable' &&
      costState === 'not_applicable' &&
      pricingCompleteness === 'not_applicable')
  if (!validCombination) invalidResponse()

  const estimatedCostNanoUSD = projectNonNegativeInt64String(record.estimated_cost_nano_usd)
  if (costState !== 'priced' && estimatedCostNanoUSD !== '0') invalidResponse()
  const outputTokens = projectNonNegativeInt64String(record.output_tokens)
  const thinkingTokens =
    record.thinking_tokens == null
      ? record.thinking_tokens
      : projectNonNegativeInt64String(record.thinking_tokens)
  if (thinkingTokens != null && BigInt(thinkingTokens) > BigInt(outputTokens)) invalidResponse()
  return {
    usage_state: usageState,
    cost_state: costState,
    pricing_completeness: pricingCompleteness,
    input_tokens: projectNonNegativeInt64String(record.input_tokens),
    cache_read_tokens: projectNonNegativeInt64String(record.cache_read_tokens),
    cache_write_5m_tokens: projectNonNegativeInt64String(record.cache_write_5m_tokens),
    cache_write_1h_tokens: projectNonNegativeInt64String(record.cache_write_1h_tokens),
    cache_write_unknown_tokens: projectNonNegativeInt64String(record.cache_write_unknown_tokens),
    output_tokens: outputTokens,
    ...(thinkingTokens === undefined ? {} : { thinking_tokens: thinkingTokens }),
    estimated_cost_nano_usd: estimatedCostNanoUSD,
  }
}

function projectModelObservation(record: Record<string, unknown>) {
  const status = projectEnum(record.status, statuses)
  const upstreamModel = projectNullableModel(record.upstream_model)
  const upstreamReportedModel = projectNullableModel(record.upstream_reported_model)
  const modelConsistency = projectEnum(record.model_consistency, modelConsistencyValues)
  const validModelObservation =
    (modelConsistency === 'not_applicable' &&
      upstreamReportedModel === null &&
      (status !== 'success' || upstreamModel === null)) ||
    (modelConsistency === 'unknown' &&
      status === 'success' &&
      upstreamModel !== null &&
      upstreamReportedModel === null) ||
    (modelConsistency === 'match' &&
      status === 'success' &&
      upstreamModel !== null &&
      upstreamReportedModel !== null) ||
    (modelConsistency === 'mismatch' &&
      status === 'success' &&
      upstreamModel !== null &&
      upstreamReportedModel !== null)
  if (!validModelObservation) invalidResponse()

  return { status, upstreamModel, upstreamReportedModel, modelConsistency }
}

function projectItemRecord(record: Record<string, unknown>): RequestLogItemDto {
  const { status, upstreamModel, upstreamReportedModel, modelConsistency } =
    projectModelObservation(record)

  return {
    request_id: projectRequestID(record.request_id),
    completed_at_ms: projectEpochMilliseconds(record.completed_at_ms),
    access_key: projectAccessKey(record.access_key),
    protocol: projectEnum(record.protocol, enabledDataProtocols),
    operation:
      record.operation === null ? null : projectEnum(record.operation, requestLogOperationValues),
    upstream_protocol:
      record.upstream_protocol === null
        ? null
        : projectEnum(record.upstream_protocol, enabledDataProtocols),
    client_model: projectNullableModel(record.client_model),
    upstream_model: upstreamModel,
    upstream_reported_model: upstreamReportedModel,
    model_consistency: modelConsistency,
    reasoning: projectReasoning(record.reasoning),
    status,
    status_code: projectStatusCode(record.status_code),
    stream: projectBoolean(record.stream),
    first_response_ms:
      record.first_response_ms === null
        ? null
        : projectSafeInteger(record.first_response_ms, { minimum: 0 }),
    duration_ms: projectSafeInteger(record.duration_ms, { minimum: 0 }),
    attempt_count: projectSafeInteger(record.attempt_count, { minimum: 0 }),
    final_attempt_duration_ms:
      record.final_attempt_duration_ms === null
        ? null
        : projectSafeInteger(record.final_attempt_duration_ms, { minimum: 0 }),
    error_code: projectString(record.error_code, { allowEmpty: true }),
    error_summary: projectString(record.error_summary, { allowEmpty: true }),
    affinity_hit: projectBoolean(record.affinity_hit),
    resolved_affinity_credential_id: projectSafeInteger(record.resolved_affinity_credential_id, {
      minimum: 0,
    }),
    first_attempt_credential_id: projectSafeInteger(record.first_attempt_credential_id, {
      minimum: 0,
    }),
    affinity_hit_assignment_reached: projectBoolean(record.affinity_hit_assignment_reached),
    continuity_hit: projectBoolean(record.continuity_hit),
    affinity_source: projectEnum(record.affinity_source, affinitySources),
    affinity_state: projectEnum(record.affinity_state, affinityStates),
    affinity_key: projectRequestLogAffinityKey(record.affinity_key),
    group_id: record.group_id === null ? null : projectSafeInteger(record.group_id, { minimum: 1 }),
    channel_id: record.channel_id === null ? null : projectChannelID(record.channel_id),
    credential_id:
      record.credential_id === null
        ? null
        : projectSafeInteger(record.credential_id, { minimum: 1 }),
    credential_name: projectString(record.credential_name, { allowEmpty: true }),
    route_mode: record.route_mode === null ? null : projectEnum(record.route_mode, routeModes),
    pricing_mode: record.pricing_mode === null ? null : projectPricingMode(record.pricing_mode),
    context_threshold_tokens:
      record.context_threshold_tokens === null
        ? null
        : projectNonNegativeInt64String(record.context_threshold_tokens),
    ...projectUsageCost(record),
    ...projectRequestLogFeedback(record),
  }
}

export function projectRequestLogItem(value: unknown): RequestLogItemDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, itemFields)
  return projectItemRecord(record)
}

export function projectRequestLogDetail(value: unknown): RequestLogDetailDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, [...itemFields, 'attempts'])
  return {
    ...projectItemRecord(record),
    attempts: projectArray(record.attempts, projectAttempt),
  }
}

export function projectRequestLogPage(value: unknown): RequestLogPageDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['items', 'next_cursor'])
  return {
    items: projectArray(record.items, projectRequestLogItem),
    next_cursor: record.next_cursor === null ? null : projectNonBlankString(record.next_cursor),
  }
}

export { normalizeRequestLogFilters } from './request-log-filters'

export interface RequestLogFacetsDto {
  groups: { id: number; name?: string }[]
  client_models: { value: string }[]
}

export function projectRequestLogFacets(value: unknown): RequestLogFacetsDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, ['groups', 'client_models'])
  return {
    groups: projectArray(record.groups, (item) => {
      const group = projectRecord(item)
      assertNoSecretLikeFields(group, ['id', 'name'])
      return {
        id: projectSafeInteger(group.id, { minimum: 1 }),
        ...(group.name === undefined ? {} : { name: projectString(group.name) }),
      }
    }),
    client_models: projectArray(record.client_models, (item) => {
      const model = projectRecord(item)
      assertNoSecretLikeFields(model, ['value'])
      return { value: projectString(model.value) }
    }),
  }
}

export function requestLogFacetsQueryOptions(
  client: ApiClient,
  filters: RequestLogFilters,
  enabled: boolean,
) {
  const normalized = normalizeRequestLogFilters(filters)
  return {
    queryKey: [...controlQueryKeys.logs.all, 'facets', normalized],
    queryFn: async ({ signal }: QueryFunctionContext) => {
      const params = new URLSearchParams()
      for (const field of requestLogFilterFields) {
        const value = normalized[field]
        if (value !== undefined) params.append(field, String(value))
      }
      const query = params.toString()
      const path: `/api/${string}` = query ? `/api/logs/facets?${query}` : '/api/logs/facets'
      return projectRequestLogFacets(await client.request(path, { method: 'GET', signal }))
    },
    enabled,
  }
}

export function requestLogQueryIdentity(filters: RequestLogFilters) {
  return controlQueryKeys.logs.list(normalizeRequestLogFilters(filters))
}

export async function listRequestLogs(
  client: ApiClient,
  filters: RequestLogFilters,
  cursor?: string,
  signal?: AbortSignal,
): Promise<RequestLogPageDto> {
  const params = new URLSearchParams()
  for (const field of requestLogFilterFields) {
    const value = filters[field]
    if (value !== undefined) params.append(field, String(value))
  }
  if (cursor !== undefined) params.append('cursor', cursor)
  const query = params.toString()
  const path: `/api/${string}` = query === '' ? '/api/logs' : `/api/logs?${query}`
  return projectRequestLogPage(await client.request(path, { method: 'GET', signal }))
}

export async function getRequestLog(
  client: ApiClient,
  requestID: string,
  signal?: AbortSignal,
): Promise<RequestLogDetailDto> {
  if (!requestIDPattern.test(requestID)) throw new InvalidResponseError()
  return projectRequestLogDetail(
    await client.request(`/api/logs/${encodeURIComponent(requestID)}`, { method: 'GET', signal }),
  )
}

export function requestLogQueryOptions(
  client: ApiClient,
  filters: RequestLogFilters,
  cursor: string | undefined,
  enabled: boolean = true,
) {
  return {
    queryKey: [...requestLogQueryIdentity(filters), 'cursor', cursor ?? null],
    queryFn: ({ signal }: QueryFunctionContext) => listRequestLogs(client, filters, cursor, signal),
    placeholderData: keepPreviousData,
    enabled: enabled,
  }
}

export function requestLogDetailQueryOptions(client: ApiClient, requestID: string | undefined) {
  return {
    queryKey:
      requestID === undefined
        ? controlQueryKeys.logs.details()
        : controlQueryKeys.logs.detail(requestID),
    queryFn: ({ signal }: QueryFunctionContext) => {
      const id = requestID
      if (id === undefined) throw new InvalidResponseError()
      return getRequestLog(client, id, signal)
    },
    enabled: requestID !== undefined,
    gcTime: 0,
  }
}
