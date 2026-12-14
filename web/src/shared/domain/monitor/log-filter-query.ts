import type { SharedRouteQueryRaw } from '@shared/routing/route-query'
import { enabledDataProtocols } from '@shared/control/protocols'
import {
  requestLogOperationValues,
  type RequestLogFilters,
  type RequestLogPageSize,
} from '@shared/control/resources/request-logs'
import { requestLogFilterFields } from '@shared/control/resources/request-log-filters'
import { isValidMonitorText, maxSignedInt64 } from './filter-validation'
import { parseRequestLogAffinityKey } from './request-log-affinity'
import {
  canonicalNonNegativeInteger,
  requestLogAffinityOutcomes,
  channelIDPattern,
  defaultRange,
  requestIDPattern,
  requestLogCostStates,
  requestLogFailureCategories,
  requestLogModelConsistencies,
  requestLogPricingCompleteness,
  requestLogRetryStates,
  requestLogStatuses,
  requestLogUsageStates,
} from './log-filter-values'

function scalar(raw: unknown): string | undefined {
  return typeof raw === 'string' ? raw : undefined
}

function parseSafeInteger(raw: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER) {
  const value = scalar(raw)
  if (value === undefined || !canonicalNonNegativeInteger.test(value)) return undefined
  const number = Number(value)
  return Number.isSafeInteger(number) && number >= minimum && number <= maximum ? number : undefined
}

function parseBoolean(raw: unknown): boolean | undefined {
  return raw === 'true' ? true : raw === 'false' ? false : undefined
}

function parseText(raw: unknown): string | undefined {
  const value = scalar(raw)
  return value && isValidMonitorText(value) ? value : undefined
}

function parseEnum<T extends string>(raw: unknown, values: readonly T[]): T | undefined {
  return typeof raw === 'string' && values.includes(raw as T) ? (raw as T) : undefined
}

function parseNanoUSD(raw: unknown): string | undefined {
  const value = scalar(raw)
  if (value === undefined || !canonicalNonNegativeInteger.test(value)) return undefined
  try {
    return BigInt(value) <= maxSignedInt64 ? value : undefined
  } catch {
    return undefined
  }
}

export interface AppliedLogFilterState {
  filters: RequestLogFilters
  invalidAffinityKey?: string
}

export function parseAppliedLogFilterState(query: Record<string, unknown>): AppliedLogFilterState {
  const filters: RequestLogFilters = {}
  const from = parseSafeInteger(query.from_ms)
  const to = parseSafeInteger(query.to_ms)
  if (from !== undefined && to !== undefined && from < to) {
    filters.from_ms = from
    filters.to_ms = to
  } else {
    Object.assign(filters, defaultRange())
  }
  const limit = parseSafeInteger(query.limit)
  filters.limit = limit === 20 || limit === 50 || limit === 100 ? (limit as RequestLogPageSize) : 20
  for (const field of ['group_id', 'access_key_id', 'credential_id'] as const) {
    const value = parseSafeInteger(query[field], 1)
    if (value !== undefined) Object.assign(filters, { [field]: value })
  }
  for (const field of [
    'retry_count_min',
    'retry_count_max',
    'first_response_min_ms',
    'first_response_max_ms',
    'duration_min_ms',
    'duration_max_ms',
    'input_tokens_min',
    'input_tokens_max',
    'output_tokens_min',
    'output_tokens_max',
  ] as const) {
    const value = parseSafeInteger(query[field])
    if (value !== undefined) Object.assign(filters, { [field]: value })
  }
  for (const field of ['final_status_code', 'attempt_status_code'] as const) {
    const value = parseSafeInteger(query[field], 0, 999)
    if (value !== undefined) Object.assign(filters, { [field]: value })
  }
  for (const field of ['client_model', 'upstream_model', 'error_code'] as const) {
    const value = parseText(query[field])
    if (value !== undefined) Object.assign(filters, { [field]: value })
  }
  const channelID = scalar(query.channel_id)
  if (channelID && channelIDPattern.test(channelID)) filters.channel_id = channelID
  const requestID = scalar(query.request_id)
  if (requestID && requestIDPattern.test(requestID)) filters.request_id = requestID
  const status = parseEnum(query.status, requestLogStatuses)
  if (status) filters.status = status
  const protocol = parseEnum(query.protocol, enabledDataProtocols)
  if (protocol) filters.protocol = protocol
  const usageState = parseEnum(query.usage_state, requestLogUsageStates)
  if (usageState) filters.usage_state = usageState
  const costState = parseEnum(query.cost_state, requestLogCostStates)
  if (costState) filters.cost_state = costState
  const completeness = parseEnum(query.pricing_completeness, requestLogPricingCompleteness)
  if (completeness) filters.pricing_completeness = completeness
  const failure = parseEnum(query.failure_category, requestLogFailureCategories)
  if (failure) filters.failure_category = failure
  const retryState = parseEnum(query.retry_state, requestLogRetryStates)
  if (retryState) filters.retry_state = retryState
  const affinityOutcome = parseEnum(query.affinity_outcome, requestLogAffinityOutcomes)
  if (affinityOutcome) filters.affinity_outcome = affinityOutcome
  const modelConsistency = parseEnum(query.model_consistency, requestLogModelConsistencies)
  if (modelConsistency) filters.model_consistency = modelConsistency
  const operation = parseEnum(query.operation, requestLogOperationValues)
  if (operation) filters.operation = operation
  for (const field of ['stream', 'cache_present'] as const) {
    const value = parseBoolean(query[field])
    if (value !== undefined) Object.assign(filters, { [field]: value })
  }
  const minCost = parseNanoUSD(query.cost_min_nano_usd)
  const maxCost = parseNanoUSD(query.cost_max_nano_usd)
  if (minCost !== undefined) filters.cost_min_nano_usd = minCost
  if (maxCost !== undefined) filters.cost_max_nano_usd = maxCost
  const affinityKey = parseRequestLogAffinityKey(query.affinity_key)
  if (affinityKey.kind === 'valid') filters.affinity_key = affinityKey.value
  return {
    filters,
    invalidAffinityKey:
      affinityKey.kind === 'invalid' && typeof affinityKey.raw === 'string'
        ? affinityKey.raw
        : affinityKey.kind === 'invalid'
          ? String(affinityKey.raw)
          : undefined,
  }
}

export function parseAppliedLogFilters(query: Record<string, unknown>): RequestLogFilters {
  return parseAppliedLogFilterState(query).filters
}

export function serializeAppliedLogFilters(filters: RequestLogFilters): SharedRouteQueryRaw {
  const query: SharedRouteQueryRaw = {}
  for (const field of requestLogFilterFields) {
    const value = filters[field]
    if (value !== undefined) query[field] = String(value)
  }
  return query
}
