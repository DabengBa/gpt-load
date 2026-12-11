import {
  attempt,
  item,
  detail,
  retryAttempt,
  terminalAttempt,
  reason,
  reasonCase,
  screenCase,
  tooltipCase,
  successfulRequest,
  successfulFinalAttempt,
  attemptSequences,
  errorItem,
  requestWithoutAttempts,
  noCandidateDetail,
  codeOnlyRetries,
  firstScreenExpectation,
} from './log-format-fixtures.mjs'

export const cases = [
  tooltipCase(
    'list tooltip shows final status, attempts and the request level key reason',
    errorItem(3, 502, 'no_available_candidate', 'The upstream account was rate limited.'),
    '最终状态：错误 · 502\n尝试次数：3\n关键原因：The upstream account was rate limited.\n错误码：no_available_candidate',
  ),
  tooltipCase(
    'list tooltip collapses a key reason whose code is the same text',
    errorItem(2, 429, 'rate_limit_exceeded', 'rate_limit_exceeded'),
    '最终状态：错误 · 429\n尝试次数：2\n关键原因：rate_limit_exceeded',
  ),
  tooltipCase(
    'list tooltip omits a zero status code',
    item({
      status: 'canceled',
      status_code: 0,
      attempt_count: 1,
      error_code: 'client_canceled',
      error_summary: '',
    }),
    '最终状态：已取消\n尝试次数：1\n关键原因：client_canceled',
  ),
  {
    name: 'list tooltip is hidden for a single attempt success',
    run: (m) =>
      m.requestLogResponseTooltipVisible(
        item({
          status: 'success',
          status_code: 200,
          attempt_count: 1,
          error_code: '',
          error_summary: '',
        }),
      ),
    expect: false,
  },
  {
    name: 'list tooltip still explains a successful request that retried',
    run: (m, ctx) => [
      m.requestLogResponseTooltipVisible(
        item({ status: 'success', status_code: 200, attempt_count: 2 }),
      ),
      m.requestLogResponseTooltip(
        item({
          status: 'success',
          status_code: 200,
          attempt_count: 2,
          error_code: '',
          error_summary: '',
        }),
        ctx.translate,
      ),
    ],
    expect: [true, '最终状态：成功 · 200\n尝试次数：2'],
  },
  screenCase(
    'drawer first screen: retried failure highlights status, attempts and the terminating attempt',
    detail(
      {
        status_code: 502,
        attempt_count: 3,
        error_code: 'no_available_candidate',
        error_summary: 'upstream exploded',
      },
      [
        retryAttempt(1, 'rate_limit_exceeded', 'was rate limited'),
        retryAttempt(2, 'rate_limit_exceeded', 'was rate limited'),
        terminalAttempt(3, 'upstream_host_error', 'upstream exploded'),
      ],
    ),
    firstScreenExpectation('错误', 502, 3, {
      key_reason_label: '关键原因 · 尝试 #3',
      key_reason_text: 'upstream exploded',
      key_reason_code: 'upstream_host_error',
      request_error_code: 'no_available_candidate',
    }),
  ),
  screenCase(
    'drawer first screen: single attempt failure repeats neither code nor reason',
    detail(
      {
        status_code: 429,
        attempt_count: 1,
        error_code: 'rate_limit_exceeded',
        error_summary: 'was rate limited',
      },
      [terminalAttempt(1, 'rate_limit_exceeded', 'was rate limited', { status_code: 429 })],
    ),
    firstScreenExpectation('错误', 429, 1, {
      key_reason_label: '关键原因 · 尝试 #1',
      key_reason_text: 'was rate limited',
      key_reason_code: 'rate_limit_exceeded',
    }),
  ),
  screenCase(
    'drawer first screen: success after a retry hides the covered failure',
    successfulRequest(
      [
        attempt({
          sequence: 1,
          action: 'retry',
          will_retry: true,
          error_summary: 'was rate limited',
        }),
        successfulFinalAttempt(),
      ],
      { attempt_count: 2 },
    ),
    firstScreenExpectation('成功', 200, 2),
  ),
  screenCase(
    'drawer first screen: canceled request falls back to the code alone',
    requestWithoutAttempts('canceled', 0, 1, 'client_canceled', ''),
    firstScreenExpectation('已取消', 0, 1, {
      key_reason_label: '关键原因',
      key_reason_text: 'client_canceled',
    }),
  ),
  screenCase(
    'drawer first screen: no attempts falls back to the request level reason',
    detail({
      status_code: 503,
      attempt_count: 0,
      error_code: 'no_available_candidate',
      error_summary: 'all candidates failed',
    }),
    firstScreenExpectation('错误', 503, 0, {
      key_reason_label: '关键原因',
      key_reason_text: 'all candidates failed',
      key_reason_code: 'no_available_candidate',
    }),
  ),
  screenCase(
    'drawer first screen: incomplete without any reason stays empty',
    requestWithoutAttempts('incomplete', 200, 0, '', ''),
    firstScreenExpectation('未完成', 200, 0),
  ),
  reasonCase(
    'middle code-only attempt never becomes the request level key reason',
    codeOnlyRetries('was rate limited'),
    reason(1, 'rate_limit_exceeded', 'was rate limited', 'summary_attempt'),
  ),
  reasonCase(
    'all code-only attempts fall back to the request level reason',
    codeOnlyRetries(''),
    reason(null, 'no_available_candidate', '', 'request'),
  ),
  {
    name: 'terminal code-only attempt keeps the key reason while sibling code-only attempts keep theirs',
    run: (m, ctx) => {
      const log = noCandidateDetail(3, [
        retryAttempt(1, 'rate_limit_exceeded', ''),
        retryAttempt(2, 'upstream_timeout', ''),
        terminalAttempt(3, 'upstream_host_error', ''),
      ])
      return {
        reason: m.requestLogKeyReason(log),
        sequences: attemptSequences(m, log).sort((left, right) => left - right),
        firstScreen: m.requestLogFirstScreen(log, ctx.translate),
      }
    },
    expect: {
      reason: reason(3, 'upstream_host_error', '', 'terminal_attempt'),
      sequences: [1, 2],
      firstScreen: firstScreenExpectation('错误', 502, 3, {
        key_reason_label: '关键原因 · 尝试 #3',
        key_reason_text: 'upstream_host_error',
        request_error_code: 'no_available_candidate',
      }),
    },
  },
  {
    name: 'code-only and summary forms of the same identity are shown once',
    run: (m) => {
      const log = detail({ error_code: 'no_available_candidate', error_summary: '' }, [
        retryAttempt(1, 'rate_limit_exceeded', ''),
        retryAttempt(2, 'rate_limit_exceeded', 'rate_limit_exceeded'),
        terminalAttempt(3, 'upstream_host_error', 'upstream exploded'),
      ])
      return {
        sequences: [...m.requestLogAttemptReasonSequences(log)].sort((left, right) => left - right),
        codeOnlyText: m.requestLogAttemptReasonText(log.attempts[0]),
        summaryText: m.requestLogAttemptReasonText(log.attempts[1]),
      }
    },
    expect: {
      sequences: [1],
      codeOnlyText: 'rate_limit_exceeded',
      summaryText: 'rate_limit_exceeded',
    },
  },
  {
    name: 'whitespace-only attempt summary is not a fallback summary',
    run: (m) => {
      const log = detail({ error_code: 'no_available_candidate', error_summary: '' }, [
        retryAttempt(1, 'rate_limit_exceeded', '  \n '),
      ])
      return {
        reason: m.requestLogKeyReason(log),
        sequences: [...m.requestLogAttemptReasonSequences(log)],
        text: m.requestLogAttemptReasonText(log.attempts[0]),
      }
    },
    expect: {
      reason: {
        sequence: null,
        error_code: 'no_available_candidate',
        error_summary: '',
        source: 'request',
      },
      sequences: [1],
      text: 'rate_limit_exceeded',
    },
  },
  {
    name: 'code-only attempt first screen stays consistent with the request level reason',
    run: (m, ctx) => {
      const log = noCandidateDetail(2, [
        retryAttempt(1, 'rate_limit_exceeded', ''),
        terminalAttempt(2, 'upstream_host_error', 'upstream exploded'),
      ])
      return {
        firstScreen: m.requestLogFirstScreen(log, ctx.translate),
        sequences: [...m.requestLogAttemptReasonSequences(log)],
        codeOnlyText: m.requestLogAttemptReasonText(log.attempts[0]),
      }
    },
    expect: {
      firstScreen: firstScreenExpectation('错误', 502, 2, {
        key_reason_label: '关键原因 · 尝试 #2',
        key_reason_text: 'upstream exploded',
        key_reason_code: 'upstream_host_error',
        request_error_code: 'no_available_candidate',
      }),
      sequences: [1],
      codeOnlyText: 'rate_limit_exceeded',
    },
  },
  {
    name: 'success never falls back to a code-only attempt reason',
    run: (m) => {
      const log = successfulRequest([
        attempt({
          sequence: 1,
          action: 'retry',
          will_retry: true,
          failure_category: 'upstream_host_error',
          error_code: 'upstream_host_error',
          error_summary: '',
        }),
        successfulFinalAttempt(),
      ])
      return m.requestLogKeyReason(log)
    },
    expect: null,
  },
]
