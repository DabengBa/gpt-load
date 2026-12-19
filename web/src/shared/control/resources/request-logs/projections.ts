import { enabledDataProtocols } from '@shared/control/protocols'
import { projectChannelID } from '@shared/control/resources/channels'
import { projectRequestLogAffinityKey } from '@shared/domain/monitor/request-log-affinity'
import {
  assertNoSecretLikeFields,
  projectArray,
  projectBoolean,
  projectEpochMilliseconds,
  projectEnum,
  projectInt64String,
  projectNonNegativeInt64String,
  projectRecord,
  projectSafeInteger,
  projectString,
} from '../projector'
import { requestLogOperationValues } from '../request-logs'
import type {
  RequestLogAttemptDto,
  RequestLogFacetsDto,
  RequestLogItemDto,
  RequestLogPricingLineDto,
  RequestLogPricingReceiptDto,
  RequestLogReasoningDto,
} from './contracts'
import {
  invalidResponse,
  projectNonBlankString,
  projectRequestID,
  projectRequestLogFeedback,
} from './common'
import {
  actions,
  affinityFallbackReasonValues,
  affinitySources,
  affinityStates,
  affinityOutcomeValues,
  attemptFields,
  costStates,
  dispatchStates,
  failureCategories,
  itemFields,
  modelConsistencyValues,
  pricingCompletenessValues,
  receiptCodes,
  receiptLineStates,
  retryStopReasonValues,
  routeModes,
  statuses,
  usageStates,
} from './validation'

// Re-export protocol constants for compatibility with callers of this projection module.

function projectPricingMode(value: unknown): string {
  const result = projectNonBlankString(value)
  if (!/^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$/.test(result)) invalidResponse()
  return result
}

function projectNullableModel(value: unknown): string | null {
  return value === null ? null : projectNonBlankString(value)
}

function projectAffinityEnum<T extends readonly string[]>(
  value: unknown,
  allowed: T,
): T[number] | 'none' {
  if (value === undefined || value === null || value === '') return 'none'
  return projectEnum(value, allowed)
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

export function projectRequestLogAttempt(value: unknown): RequestLogAttemptDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, attemptFields)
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

export function projectRequestLogItemRecord(
  value: unknown,
  extraFields: readonly string[] = [],
): RequestLogItemDto {
  const record = projectRecord(value)
  assertNoSecretLikeFields(record, [...itemFields, ...extraFields])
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
    affinity_outcome: projectAffinityEnum(record.affinity_outcome, affinityOutcomeValues),
    affinity_fallback_reason: projectAffinityEnum(
      record.affinity_fallback_reason,
      affinityFallbackReasonValues,
    ),
    retry_stop_reason: projectAffinityEnum(record.retry_stop_reason, retryStopReasonValues),
    dispatch_reason_summary:
      record.dispatch_reason_summary === undefined
        ? ''
        : projectString(record.dispatch_reason_summary, { allowEmpty: true }),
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

export function projectRequestLogFacetsRecord(value: unknown): RequestLogFacetsDto {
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
