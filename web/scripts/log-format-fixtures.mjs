// 请求日志 DTO 的最小构造器：本脚本只验证纯函数，不加载真实项目数据。
function attempt(overrides = {}) {
  return {
    sequence: 1,
    group_id: 1,
    group_name: 'Group',
    channel_id: 'openai',
    credential_id: 1,
    credential_name: 'key-••••',
    operation: 'chat_completion',
    route_mode: 'native',
    upstream_model: 'gpt-x',
    upstream_request_id: null,
    dispatch_state: 'not_sent',
    response_started: true,
    upstream_protocol: 'openai',
    reasoning: null,
    feedback_status: null,
    feedback_reason: null,
    provider_first_response_ms: null,
    provider_tokens_per_second: null,
    status_code: 502,
    duration_ms: 12,
    failure_category: 'upstream_host_error',
    failure_origin: 'upstream',
    failure_scope: 'group',
    retry_directive: 'next_candidate',
    effect: 'none',
    rule_id: 'rule.1',
    action: 'terminate',
    will_retry: false,
    error_code: 'upstream_host_error',
    error_summary: 'upstream exploded',
    committed: false,
    pricing_receipt: null,
    ...overrides,
  }
}

function item(overrides = {}) {
  return {
    request_id: '00000000-0000-4000-8000-000000000000',
    status: 'error',
    status_code: 502,
    attempt_count: 1,
    feedback_status: null,
    feedback_reason: null,
    provider_first_response_ms: null,
    provider_tokens_per_second: null,
    error_code: 'upstream_host_error',
    error_summary: 'upstream exploded',
    ...overrides,
  }
}

function detail(overrides = {}, attempts = []) {
  return { ...item(overrides), attempts }
}

function retryAttempt(sequence, error_code, error_summary) {
  return attempt({ sequence, action: 'retry', will_retry: true, error_code, error_summary })
}

function terminalAttempt(sequence, error_code, error_summary, overrides = {}) {
  return attempt({ sequence, action: 'terminate', error_code, error_summary, ...overrides })
}

function reason(sequence, error_code, error_summary, source) {
  return { sequence, error_code, error_summary, source }
}

function reasonCase(name, log, expect) {
  return { name, run: (m) => m.requestLogKeyReason(log), expect }
}

function sequenceCase(name, log, expect, sorted = true) {
  return {
    name,
    run: (m) => {
      const sequences = [...m.requestLogAttemptReasonSequences(log)]
      return sorted ? sequences.sort((left, right) => left - right) : sequences
    },
    expect,
  }
}

function screenCase(name, log, expect) {
  return { name, run: (m, ctx) => m.requestLogFirstScreen(log, ctx.translate), expect }
}

function tooltipCase(name, log, expect) {
  return { name, run: (m, ctx) => m.requestLogResponseTooltip(log, ctx.translate), expect }
}

function reasonCodeCase(name, value, expect) {
  return { name, run: (m) => m.requestLogKeyReasonCode(value), expect }
}

function successfulRequest(attempts, overrides = {}) {
  return detail(
    { status: 'success', status_code: 200, error_code: '', error_summary: '', ...overrides },
    attempts,
  )
}

function successfulFinalAttempt() {
  return terminalAttempt(2, '', '', { failure_category: 'ok' })
}

function attemptSequences(m, log) {
  return [...m.requestLogAttemptReasonSequences(log)]
}

function errorItem(attempt_count, status_code, error_code, error_summary) {
  return item({ status: 'error', status_code, attempt_count, error_code, error_summary })
}

function requestWithoutAttempts(status, status_code, attempt_count, error_code, error_summary) {
  return detail({ status, status_code, attempt_count, error_code, error_summary })
}

function noCandidateDetail(attempt_count, attempts, error_summary = '') {
  return detail({ error_code: 'no_available_candidate', error_summary, attempt_count }, attempts)
}

function rateLimitThen(lastAttempt) {
  return detail({}, [retryAttempt(1, 'rate_limit_exceeded', 'was rate limited'), lastAttempt])
}

function codeOnlyRetries(firstSummary) {
  return detail({ error_code: 'no_available_candidate', error_summary: '' }, [
    retryAttempt(1, 'rate_limit_exceeded', firstSummary),
    retryAttempt(2, 'upstream_timeout', ''),
  ])
}

function firstScreenExpectation(status, status_code, attempt_count, reason = {}) {
  return {
    status,
    status_code,
    attempt_count,
    key_reason_label: '',
    key_reason_text: '',
    key_reason_code: '',
    request_error_code: '',
    ...reason,
  }
}

export {
  attempt,
  item,
  detail,
  retryAttempt,
  terminalAttempt,
  reason,
  reasonCase,
  sequenceCase,
  screenCase,
  tooltipCase,
  reasonCodeCase,
  successfulRequest,
  successfulFinalAttempt,
  attemptSequences,
  errorItem,
  requestWithoutAttempts,
  noCandidateDetail,
  rateLimitThen,
  codeOnlyRetries,
  firstScreenExpectation,
}
