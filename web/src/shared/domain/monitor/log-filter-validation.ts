import { isValidMonitorText } from './filter-validation'
import { parseLocalDateTime } from '@shared/lib/time'
import { usdToNanoUSD } from './log-filter-draft'
import { parseRequestLogAffinityKey } from './request-log-affinity'
import {
  canonicalNonNegativeInteger,
  channelIDPattern,
  requestIDPattern,
  type LogFilterDraft,
  type LogFilterErrors,
} from './log-filter-values'

function validateIntegerField(
  errors: LogFilterErrors,
  draft: LogFilterDraft,
  field: keyof LogFilterDraft,
  maximum = Number.MAX_SAFE_INTEGER,
): void {
  const value = draft[field]
  if (!value) return
  const parsed = Number(value)
  if (
    !canonicalNonNegativeInteger.test(value) ||
    !Number.isSafeInteger(parsed) ||
    parsed > maximum
  ) {
    errors[field] = 'monitor.logs.errors.nonNegativeInteger'
  }
}

export function validateLogFilterDraft(draft: LogFilterDraft): LogFilterErrors {
  const errors: LogFilterErrors = {}
  const from = parseLocalDateTime(draft.from)
  const to = parseLocalDateTime(draft.to)
  if (!from) errors.from = 'monitor.logs.errors.dateTime'
  if (!to) errors.to = 'monitor.logs.errors.dateTime'
  if (from && to && from.getTime() >= to.getTime()) errors.to = 'monitor.logs.errors.range'
  for (const field of ['group_id', 'access_key_id', 'credential_id'] as const) {
    validateIntegerField(errors, draft, field)
    if (draft[field] === '0') errors[field] = 'monitor.logs.errors.positiveId'
  }
  if (draft.channel_id && !channelIDPattern.test(draft.channel_id)) {
    errors.channel_id = 'monitor.logs.errors.channelId'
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
    validateIntegerField(errors, draft, field)
  }
  for (const field of ['final_status_code', 'attempt_status_code'] as const) {
    validateIntegerField(errors, draft, field, 999)
  }
  for (const field of ['client_model', 'upstream_model', 'error_code'] as const) {
    if (draft[field] && !isValidMonitorText(draft[field])) {
      errors[field] = 'monitor.logs.errors.text'
    }
  }
  if (draft.request_id && !requestIDPattern.test(draft.request_id)) {
    errors.request_id = 'monitor.logs.errors.requestId'
  }
  if (draft.cost_min_usd && usdToNanoUSD(draft.cost_min_usd) === undefined) {
    errors.cost_min_usd = 'monitor.logs.errors.usd'
  }
  if (draft.cost_max_usd && usdToNanoUSD(draft.cost_max_usd) === undefined) {
    errors.cost_max_usd = 'monitor.logs.errors.usd'
  }
  if (draft.affinity_key && parseRequestLogAffinityKey(draft.affinity_key).kind === 'invalid') {
    errors.affinity_key = 'monitor.logs.errors.affinityKey'
  }
  for (const [minimum, maximum] of [
    ['retry_count_min', 'retry_count_max'],
    ['first_response_min_ms', 'first_response_max_ms'],
    ['duration_min_ms', 'duration_max_ms'],
    ['input_tokens_min', 'input_tokens_max'],
    ['output_tokens_min', 'output_tokens_max'],
  ] as const) {
    if (!errors[minimum] && !errors[maximum] && draft[minimum] && draft[maximum]) {
      if (Number(draft[minimum]) > Number(draft[maximum])) {
        errors[maximum] = 'monitor.logs.errors.numericRange'
      }
    }
  }
  const minCost = usdToNanoUSD(draft.cost_min_usd)
  const maxCost = usdToNanoUSD(draft.cost_max_usd)
  if (minCost !== undefined && maxCost !== undefined && BigInt(minCost) > BigInt(maxCost)) {
    errors.cost_max_usd = 'monitor.logs.errors.numericRange'
  }
  return errors
}
