import { maxSignedInt64 } from './filter-validation'
import { serializeRequestLogAffinityKey } from './request-log-affinity'
import { canonicalNonNegativeInteger, defaultRange, type LogFilterDraft } from './log-filter-values'
import type {
  RequestLogCostState,
  RequestLogFilters,
  RequestLogModelConsistency,
  RequestLogOperation,
  RequestLogPricingCompleteness,
  RequestLogRetryState,
  RequestLogStatus,
  RequestLogUsageState,
} from '@shared/control/resources/request-logs'

function emptyDraft(): LogFilterDraft {
  return {
    from: '',
    to: '',
    group_id: '',
    channel_id: '',
    credential_id: '',
    status: '',
    client_model: '',
    upstream_model: '',
    model_consistency: '',
    access_key_id: '',
    request_id: '',
    protocol: '',
    operation: '',
    stream: '',
    final_status_code: '',
    usage_state: '',
    cost_state: '',
    pricing_completeness: '',
    cache_present: '',
    attempt_status_code: '',
    failure_category: '',
    error_code: '',
    retry_state: '',
    retry_count_min: '',
    retry_count_max: '',
    first_response_min_ms: '',
    first_response_max_ms: '',
    duration_min_ms: '',
    duration_max_ms: '',
    input_tokens_min: '',
    input_tokens_max: '',
    output_tokens_min: '',
    output_tokens_max: '',
    cost_min_usd: '',
    cost_max_usd: '',
    affinity_key: '',
    affinity_outcome: '',
  }
}

function toLocalDateTime(value: number | undefined): string {
  if (value === undefined || !Number.isSafeInteger(value) || value < 0) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  const pad = (part: number) => String(part).padStart(2, '0')
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

function nanoUSDToUSD(value: string | undefined): string {
  if (value === undefined || !canonicalNonNegativeInteger.test(value)) return ''
  const padded = value.padStart(10, '0')
  const whole = padded.slice(0, -9)
  const fraction = padded.slice(-9).replace(/0+$/u, '')
  return fraction ? `${whole}.${fraction}` : whole
}

export function usdToNanoUSD(value: string): string | undefined {
  const match = value.match(/^(0|[1-9]\d*)(?:\.(\d{1,9}))?$/u)
  if (!match) return undefined
  const whole = match[1]
  const fraction = (match[2] ?? '').padEnd(9, '0')
  if (whole === undefined) return undefined
  const nanoUSD = BigInt(whole) * 1_000_000_000n + BigInt(fraction || '0')
  return nanoUSD <= maxSignedInt64 ? nanoUSD.toString() : undefined
}

export function createLogFilterDraft(filters: RequestLogFilters = defaultRange()): LogFilterDraft {
  return {
    ...emptyDraft(),
    from: toLocalDateTime(filters.from_ms),
    to: toLocalDateTime(filters.to_ms),
    group_id: filters.group_id === undefined ? '' : String(filters.group_id),
    channel_id: filters.channel_id ?? '',
    credential_id: filters.credential_id === undefined ? '' : String(filters.credential_id),
    status: filters.status ?? '',
    client_model: filters.client_model ?? '',
    upstream_model: filters.upstream_model ?? '',
    model_consistency: filters.model_consistency ?? '',
    access_key_id: filters.access_key_id === undefined ? '' : String(filters.access_key_id),
    request_id: filters.request_id ?? '',
    protocol: filters.protocol ?? '',
    operation: filters.operation ?? '',
    stream: filters.stream === undefined ? '' : String(filters.stream),
    final_status_code:
      filters.final_status_code === undefined ? '' : String(filters.final_status_code),
    usage_state: filters.usage_state ?? '',
    cost_state: filters.cost_state ?? '',
    pricing_completeness: filters.pricing_completeness ?? '',
    cache_present: filters.cache_present === undefined ? '' : String(filters.cache_present),
    attempt_status_code:
      filters.attempt_status_code === undefined ? '' : String(filters.attempt_status_code),
    failure_category: filters.failure_category ?? '',
    error_code: filters.error_code ?? '',
    retry_state: filters.retry_state ?? '',
    retry_count_min: filters.retry_count_min === undefined ? '' : String(filters.retry_count_min),
    retry_count_max: filters.retry_count_max === undefined ? '' : String(filters.retry_count_max),
    first_response_min_ms:
      filters.first_response_min_ms === undefined ? '' : String(filters.first_response_min_ms),
    first_response_max_ms:
      filters.first_response_max_ms === undefined ? '' : String(filters.first_response_max_ms),
    duration_min_ms: filters.duration_min_ms === undefined ? '' : String(filters.duration_min_ms),
    duration_max_ms: filters.duration_max_ms === undefined ? '' : String(filters.duration_max_ms),
    input_tokens_min:
      filters.input_tokens_min === undefined ? '' : String(filters.input_tokens_min),
    input_tokens_max:
      filters.input_tokens_max === undefined ? '' : String(filters.input_tokens_max),
    output_tokens_min:
      filters.output_tokens_min === undefined ? '' : String(filters.output_tokens_min),
    output_tokens_max:
      filters.output_tokens_max === undefined ? '' : String(filters.output_tokens_max),
    cost_min_usd: nanoUSDToUSD(filters.cost_min_nano_usd),
    cost_max_usd: nanoUSDToUSD(filters.cost_max_nano_usd),
    affinity_key: filters.affinity_key ?? '',
    affinity_outcome: filters.affinity_outcome ?? '',
  }
}

export function applyLogFilterDraft(draft: LogFilterDraft): RequestLogFilters {
  const filters: RequestLogFilters = {}
  if (draft.from) filters.from_ms = new Date(draft.from).getTime()
  if (draft.to) filters.to_ms = new Date(draft.to).getTime()
  if (draft.group_id) filters.group_id = Number(draft.group_id)
  if (draft.channel_id) filters.channel_id = draft.channel_id
  if (draft.credential_id) filters.credential_id = Number(draft.credential_id)
  if (draft.status) filters.status = draft.status as RequestLogStatus
  if (draft.client_model) filters.client_model = draft.client_model
  if (draft.upstream_model) filters.upstream_model = draft.upstream_model
  if (draft.model_consistency) {
    filters.model_consistency = draft.model_consistency as RequestLogModelConsistency
  }
  if (draft.access_key_id) filters.access_key_id = Number(draft.access_key_id)
  if (draft.request_id) filters.request_id = draft.request_id
  if (draft.protocol) filters.protocol = draft.protocol as RequestLogFilters['protocol']
  if (draft.operation) filters.operation = draft.operation as RequestLogOperation
  if (draft.stream) filters.stream = draft.stream === 'true'
  if (draft.final_status_code) filters.final_status_code = Number(draft.final_status_code)
  if (draft.usage_state) filters.usage_state = draft.usage_state as RequestLogUsageState
  if (draft.cost_state) filters.cost_state = draft.cost_state as RequestLogCostState
  if (draft.pricing_completeness) {
    filters.pricing_completeness = draft.pricing_completeness as RequestLogPricingCompleteness
  }
  if (draft.cache_present) filters.cache_present = draft.cache_present === 'true'
  if (draft.attempt_status_code) filters.attempt_status_code = Number(draft.attempt_status_code)
  if (draft.failure_category) {
    filters.failure_category = draft.failure_category as RequestLogFilters['failure_category']
  }
  if (draft.error_code) filters.error_code = draft.error_code
  if (draft.retry_state) filters.retry_state = draft.retry_state as RequestLogRetryState
  if (draft.affinity_outcome) {
    filters.affinity_outcome = draft.affinity_outcome as RequestLogFilters['affinity_outcome']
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
    if (draft[field]) Object.assign(filters, { [field]: Number(draft[field]) })
  }
  const costMin = usdToNanoUSD(draft.cost_min_usd)
  const costMax = usdToNanoUSD(draft.cost_max_usd)
  if (costMin !== undefined) filters.cost_min_nano_usd = costMin
  if (costMax !== undefined) filters.cost_max_nano_usd = costMax
  if (draft.affinity_key) {
    filters.affinity_key = serializeRequestLogAffinityKey(draft.affinity_key)
  }
  return filters
}
